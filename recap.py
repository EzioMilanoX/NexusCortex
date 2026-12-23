"""R.E.C.A.P. — revisão semanal dos projetos pessoais (conceito SYS-16).

Duas metades, com a fronteira no lugar de sempre deste projeto:

  1. COLETA (determinística, sem LLM): para cada repositório de
     PersonalProjects, os commits da janela (data + mensagem), as alterações
     locais sem commit e a linha do projeto no PROJECTS.md. Vira um resumo em
     texto com teto de tamanho — o qwen 7B roda com num_ctx 8192, e o resumo
     entra no prompt de dois agentes.
  2. EQUIPE (LLM): Revisor de Projetos escreve o relatório, o Crítico de
     Texto o confere contra os mesmos dados (corta progresso que não está nos
     commits) e, no formato "roteiro", o Roteirista adapta para duas vozes no
     formato que o Estúdio de Podcast narra.

O palpite de próximo passo é só texto: nada aqui escreve no PROJECTS.md.

Uso:
  python recap.py                      # relatório dos últimos 7 dias
  python recap.py --dias 14 --roteiro  # roteiro para o Estúdio de Podcast
  python recap.py --so-coletar         # só a coleta (sem Ollama), na tela
  python recap.py --raiz D:/outros     # outra pasta de projetos (roda aqui mesmo)
  python recap.py --local              # roda aqui mesmo com a API no ar

Com a API no ar (GET /fila responde em NCX_API, padrão http://127.0.0.1:8000),
o recap entra na MESMA fila dos outros jobs (POST /recap) em vez de disputar a
GPU com eles, e o CLI acompanha pelo /status até terminar.

A pasta de projetos padrão é a pasta-mãe deste projeto (PersonalProjects);
a variável NCX_PROJETOS troca. A API (POST /recap) usa SEMPRE essa pasta
configurada no servidor — nunca um caminho vindo do cliente, porque a API não
tem autenticação e git log de pasta arbitrária seria vazamento de dados.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

from crewai import LLM, Crew, Process, Task

import gpu
import main
import podcast as estudio
from especialistas import (
    criar_critico_texto,
    criar_revisor_projetos,
    criar_roteirista_semanal,
)

FORMATOS = ("relatorio", "roteiro")
DIAS_MAX = 60

# Teto do resumo que vai para o prompt. ~4500 caracteres ≈ 1,3 mil tokens; o
# resumo aparece em DUAS tarefas (Revisor e Crítico), e ainda precisa sobrar
# contexto para backstory, saída do Revisor e resposta dentro dos 8k.
LIMITE_RESUMO = 4500
LIMITE_PROXIMO_PASSO = 200
LIMITE_MENSAGEM = 90

_STATUS_POR_EMOJI = {
    "🟢": "ativo",
    "🟡": "protótipo",
    "🔵": "lançado",
    "⚪": "pausado",
    "🟣": "ideia",
}
# Status em que ficar sem commit é o esperado — não entra como "parado".
_STATUS_QUIETOS = frozenset({"pausado", "ideia"})
# Pastas que o `git status` da coleta não conta como "alterado sem commit":
# planejamento (o brainstorm de cada projeto fica fora do git de propósito)
# não é trabalho no projeto, e com ele um projeto parado parecia andando.
IGNORAR_NO_STATUS = ("docs/brainstorm",)


class ErroRecap(RuntimeError):
    """Falha da revisão semanal com mensagem pronta para o usuário."""


# ---------------------------------------------------------------------------
# 1. COLETA
# ---------------------------------------------------------------------------
@dataclass
class EstadoProjeto:
    nome: str
    pasta: str
    tem_git: bool
    status: str = ""
    proximo_passo: str = ""
    commits: list[tuple[str, str]] = field(default_factory=list)  # (data, mensagem)
    ultimo_commit: str = ""
    alteracoes_locais: int = 0

    @property
    def mexido(self) -> bool:
        """Teve commit na janela OU tem trabalho local ainda sem commit."""
        return bool(self.commits) or self.alteracoes_locais > 0

    @property
    def parado(self) -> bool:
        return self.tem_git and not self.mexido and self.status not in _STATUS_QUIETOS

    def como_dict(self) -> dict:
        dados = asdict(self)
        dados["commits"] = [{"data": d, "mensagem": m} for d, m in self.commits]
        dados["parado"] = self.parado
        return dados


Git = Callable[[Path, list[str]], str]


def executar_git(repo: Path, args: list[str]) -> str:
    """Roda um git de LEITURA no repositório e devolve o stdout ("" se falhar).

    Mesmas cercas do terminal do main.py: shell=False, stdin fechado, timeout.
    Nunca levanta — um repositório quebrado não pode derrubar a coleta inteira.
    """
    try:
        resultado = subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            shell=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return ""
    return resultado.stdout if resultado.returncode == 0 else ""


def raiz_padrao() -> Path:
    """Pasta de projetos: NCX_PROJETOS, ou a pasta-mãe do NexusCortex."""
    return Path(os.environ.get("NCX_PROJETOS") or main.BASE_DIR.parent)


def _extrair_proximo(celula: str) -> str:
    """Da célula 'Próximo passo' (que acumula histórico), fica o último
    'Próximo: ...' quando existe — é a parte que interessa ao revisor."""
    texto = celula.replace("**", "").strip()
    achados = list(re.finditer(r"Pr[óo]ximo[^:|]{0,20}:\s*", texto, flags=re.IGNORECASE))
    if achados:
        texto = texto[achados[-1].end():]
    texto = " ".join(texto.split())
    if len(texto) > LIMITE_PROXIMO_PASSO:
        texto = texto[: LIMITE_PROXIMO_PASSO - 1].rstrip() + "…"
    return texto


def ler_projects_md(caminho: Path) -> dict[str, dict]:
    """Lê a tabela do PROJECTS.md: {nome: {"status", "proximo_passo"}}.

    Colunas esperadas: Projeto | Status | Stack | O que é | Último commit |
    Próximo passo. Uma barra "|" dentro do texto do próximo passo não quebra a
    leitura: tudo a partir da 6ª coluna é juntado de volta.
    """
    if not caminho.is_file():
        return {}
    projetos: dict[str, dict] = {}
    for linha in caminho.read_text(encoding="utf-8", errors="replace").splitlines():
        linha = linha.strip()
        # A chave é o ALVO do link (o nome da pasta), não o texto: "[Sistema
        # de Estudos Automatizado (S.E.A.)](<...Automatizado(S.E.A.)>/)" tem
        # um espaço a mais no texto do que na pasta.
        # Alvo entre <> pode ter parênteses ("<NexusCortex(NCX)>/"); sem <>,
        # vai até o primeiro ")".
        m = re.match(r"^\|\s*\[([^\]]+)\]\((?:<([^>]*)>|([^)<>]*))/?\)", linha)
        if not m:
            continue
        celulas = [c.strip() for c in linha.strip("|").split("|")]
        if len(celulas) < 6:
            continue
        emoji = celulas[1].strip()
        alvo = (m.group(2) or m.group(3) or "").strip().rstrip("/")
        pasta = alvo or m.group(1).strip()
        projetos[pasta] = {
            "status": _STATUS_POR_EMOJI.get(emoji, emoji),
            "proximo_passo": _extrair_proximo("|".join(celulas[5:])),
        }
    return projetos


def comando_status(ignorar: tuple[str, ...] = IGNORAR_NO_STATUS) -> list[str]:
    """`git status --porcelain` sem as pastas de `ignorar` (pathspec de exclusão).

    Pasta não rastreada que só tem coisa ignorada some da saída; se tiver
    outro arquivo junto (ex.: `docs/` com brainstorm e um manual novo), a
    linha `?? docs/` continua lá e conta como alteração.
    """
    return ["status", "--porcelain", "--", ".", *(f":(exclude){p}" for p in ignorar)]


def coletar_estado(raiz: Path, dias: int = 7, git: Git | None = None) -> list[EstadoProjeto]:
    """Junta, por projeto, o git da janela e a linha do PROJECTS.md.

    Projeto = subpasta da raiz (menos as que começam com '_' ou '.', como
    _templates). `git` é injetável para os testes não dependerem de repositório
    de verdade.
    """
    git = git or executar_git
    raiz = Path(raiz)
    if not raiz.is_dir():
        raise ErroRecap(f"Pasta de projetos não encontrada: {raiz}")

    tabela = ler_projects_md(raiz / "PROJECTS.md")
    estados: list[EstadoProjeto] = []
    for pasta in sorted(p for p in raiz.iterdir() if p.is_dir()):
        if pasta.name.startswith(("_", ".")):
            continue
        linha = tabela.get(pasta.name, {})
        estado = EstadoProjeto(
            nome=pasta.name,
            pasta=str(pasta),
            tem_git=(pasta / ".git").exists(),
            status=linha.get("status", ""),
            proximo_passo=linha.get("proximo_passo", ""),
        )
        if estado.tem_git:
            log = git(pasta, [
                "log", f"--since={dias}.days.ago", "--no-merges",
                "--date=short", "--pretty=format:%ad%x09%s",
            ])
            for registro in log.splitlines():
                data, _, mensagem = registro.partition("\t")
                if mensagem.strip():
                    estado.commits.append((data.strip(), mensagem.strip()))
            estado.ultimo_commit = git(
                pasta, ["log", "-1", "--date=short", "--pretty=format:%ad"]
            ).strip()
            estado.alteracoes_locais = sum(
                1 for ln in git(pasta, comando_status()).splitlines() if ln.strip()
            )
        estados.append(estado)
    return estados


def _bloco_projeto(estado: EstadoProjeto, max_commits: int) -> str:
    linhas = [f"### {estado.nome} (status: {estado.status or 'sem registro'})"]
    if estado.proximo_passo:
        linhas.append(f"Próximo passo anotado: {estado.proximo_passo}")
    for data, mensagem in estado.commits[:max_commits]:
        if len(mensagem) > LIMITE_MENSAGEM:
            mensagem = mensagem[: LIMITE_MENSAGEM - 1] + "…"
        linhas.append(f"- {data} {mensagem}")
    if len(estado.commits) > max_commits:
        linhas.append(f"- (+{len(estado.commits) - max_commits} commits)")
    if not estado.commits:
        linhas.append("- nenhum commit na janela")
    if estado.alteracoes_locais:
        linhas.append(f"- {estado.alteracoes_locais} arquivo(s) alterado(s) sem commit")
    return "\n".join(linhas)


def resumo_para_prompt(
    estados: list[EstadoProjeto], dias: int, limite: int = LIMITE_RESUMO
) -> str:
    """Texto que vai para o prompt: ativos em detalhe, parados numa linha.

    Para caber no teto, corta commits por projeto (6 -> 4 -> 2 -> 1) antes de
    truncar o texto — perder o 5º commit de um projeto é melhor que perder um
    projeto inteiro do fim da lista.
    """
    mexidos = sorted(
        (e for e in estados if e.mexido),
        key=lambda e: (-len(e.commits), e.nome.lower()),
    )
    parados = [e for e in estados if e.parado]
    quietos = [e for e in estados if e.tem_git and not e.mexido and not e.parado]
    sem_git = [e for e in estados if not e.tem_git]

    def rodape() -> list[str]:
        partes = []
        if parados:
            partes.append("## Parados (sem commit e sem alteração local)\n" + "\n".join(
                f"- {e.nome}: último commit {e.ultimo_commit or 'desconhecido'}"
                + (f"; próximo passo anotado: {e.proximo_passo}" if e.proximo_passo else "")
                for e in parados
            ))
        if quietos:
            partes.append("Pausados/ideias sem movimento (esperado): "
                          + ", ".join(e.nome for e in quietos))
        if sem_git:
            partes.append("Sem git (fora da revisão): " + ", ".join(e.nome for e in sem_git))
        return partes

    cabecalho = (
        f"Janela: últimos {dias} dias (até {datetime.now():%Y-%m-%d}). "
        f"{len(mexidos)} projeto(s) com movimento, {len(parados)} parado(s)."
    )
    texto = ""
    for max_commits in (6, 4, 2, 1):
        corpo = [cabecalho, "## Projetos com movimento"]
        corpo += [_bloco_projeto(e, max_commits) for e in mexidos] or ["(nenhum)"]
        texto = "\n\n".join(corpo + rodape())
        if len(texto) <= limite:
            return texto
    return texto[: limite - 30].rstrip() + "\n[... resumo truncado ...]"


# ---------------------------------------------------------------------------
# 2. EQUIPE
# ---------------------------------------------------------------------------
def _bloco_dados(resumo: str) -> str:
    return f"<<<DADOS DA SEMANA>>>\n{resumo}\n<<<FIM DOS DADOS>>>\n\n"


def montar_equipe_recap(
    resumo: str,
    llm: LLM,
    formato: str = "relatorio",
    minutos: int = 5,
) -> Crew:
    """Revisor -> Crítico (-> Roteirista, no formato 'roteiro'). Sequencial.

    O Crítico recebe os DADOS de novo (e não só o relatório): conferir contra
    a fonte é o trabalho dele. É o que ataca o risco anotado no blueprint —
    "um 7B confunde projetos parecidos e inventa progresso".
    """
    if formato not in FORMATOS:
        raise ErroRecap(f"Formato desconhecido: {formato}. Use: {', '.join(FORMATOS)}")

    revisor = criar_revisor_projetos(llm)
    critico = criar_critico_texto(llm)

    relatorio = Task(
        description=(
            _bloco_dados(resumo)
            + "Com base SOMENTE nos dados acima, monte a revisão semanal em "
            "markdown, neste formato:\n"
            "# Revisão semanal\n"
            "## Resumo da semana\n(2 ou 3 frases)\n"
            "## Projetos com movimento\n"
            "### <nome exato do projeto>\n"
            "- Feito: <o que os commits mostram>\n"
            "- Em relação ao próximo passo anotado: <andou / desviou / não tocou>\n"
            "- Palpite de próximo passo: <uma ação concreta>\n"
            "## Parados\n- <projeto>: <último commit> — <o que faltava, se anotado>\n"
            "## Foco sugerido\n(um projeto e uma frase do porquê)"
        ),
        expected_output="A revisão semanal em markdown, no formato pedido.",
        agent=revisor,
    )
    conferencia = Task(
        description=(
            _bloco_dados(resumo)
            + "Confira a revisão semanal do Revisor de Projetos (no contexto) "
            "contra os DADOS acima:\n"
            "- corte qualquer progresso que não esteja nos commits ou nas "
            "alterações locais;\n"
            "- corrija nome de projeto trocado ou inventado;\n"
            "- garanta que todo projeto da lista de parados está em 'Parados';\n"
            "- mantenha os palpites de próximo passo, marcados como palpite.\n"
            "Devolva APENAS a revisão final corrigida, no mesmo formato "
            "markdown, sem comentar a revisão que você fez."
        ),
        expected_output="A revisão semanal corrigida, em markdown, sem comentários.",
        agent=critico,
        context=[relatorio],
    )

    agentes = [revisor, critico]
    tarefas = [relatorio, conferencia]
    if formato == "roteiro":
        roteirista = criar_roteirista_semanal(llm)
        nomes = [a.nome for a in estudio.APRESENTADORES_PADRAO]
        palavras = max(120, int(minutos * estudio.PALAVRAS_POR_MINUTO))
        roteiro = Task(
            description=(
                "Adapte a revisão semanal corrigida (no contexto) num diálogo "
                f"de cerca de {minutos} minutos (~{palavras} palavras) entre "
                f"{nomes[0]} e {nomes[1]}.\n"
                f"FORMATO OBRIGATÓRIO: uma fala por linha, '{nomes[0]}: texto' "
                f"ou '{nomes[1]}: texto'. Nada além das falas — sem título, sem "
                "rubrica, sem markdown, sem lista.\n"
                "Ordem: abertura da revisão da semana; os projetos com "
                "movimento; uma menção aos parados; fechamento com o foco "
                "sugerido. Use só os fatos da revisão."
            ),
            expected_output=f"Falas no formato '{nomes[0]}: texto', uma por linha.",
            agent=roteirista,
            context=[conferencia],
        )
        agentes.append(roteirista)
        tarefas.append(roteiro)

    return Crew(agents=agentes, tasks=tarefas, process=Process.sequential, verbose=True)


def gerar_recap(
    dias: int = 7,
    formato: str = "relatorio",
    *,
    minutos: int = 5,
    raiz: Path | None = None,
    llm: LLM | None = None,
    git: Git | None = None,
    pasta_saida: Path | None = None,
) -> dict:
    """Coleta, roda a equipe e salva. Fonte única do CLI e do POST /recap.

    Mede o tempo de cada etapa (coleta e uma por agente, pelo `task_callback`
    da crew) e grava, ao lado da saída, um `_etapas.md` com os tempos e o
    texto de CADA agente: é o que deixa conferir, contra os commits, se o
    Crítico cortou o progresso que o Revisor inventou.
    """
    if not 1 <= dias <= DIAS_MAX:
        raise ErroRecap(f"dias deve ficar entre 1 e {DIAS_MAX}.")
    if formato not in FORMATOS:
        raise ErroRecap(f"Formato desconhecido: {formato}. Use: {', '.join(FORMATOS)}")

    tempos: dict[str, float] = {}
    inicio = time.perf_counter()
    estados = coletar_estado(raiz or raiz_padrao(), dias, git)
    if not any(e.tem_git for e in estados):
        raise ErroRecap("Nenhum repositório git encontrado na pasta de projetos.")
    resumo = resumo_para_prompt(estados, dias)
    tempos["coleta"] = round(time.perf_counter() - inicio, 1)

    equipe = montar_equipe_recap(resumo, llm or main.criar_llm(), formato, minutos)
    nomes_etapas = list(ETAPAS_RECAP[: 3 if formato == "roteiro" else 2])
    marca = [time.perf_counter()]

    def _fim_de_tarefa(_saida_tarefa) -> None:
        agora = time.perf_counter()
        indice = len(tempos) - 1  # a coleta já está em `tempos`
        nome = nomes_etapas[indice] if indice < len(nomes_etapas) else f"tarefa {indice + 1}"
        tempos[nome] = round(agora - marca[0], 1)
        marca[0] = agora

    try:
        equipe.task_callback = _fim_de_tarefa
    except (AttributeError, ValueError, TypeError):
        pass  # equipe falsa dos testes, ou versão do CrewAI sem o campo
    saida = equipe.kickoff()
    bruto = main.limpar_saida(getattr(saida, "raw", None) or str(saida))

    pasta = pasta_saida or (main.OUTPUT_DIR / "recap")
    pasta.mkdir(parents=True, exist_ok=True)
    carimbo = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    resultado = {
        "formato": formato,
        "dias": dias,
        "resumo": resumo,
        "com_movimento": [e.nome for e in estados if e.mexido],
        "parados": [e.nome for e in estados if e.parado],
        "tempos": tempos,
    }
    etapas = relatorio_de_etapas(saida, nomes_etapas, tempos, resumo)
    if etapas:
        arquivo_etapas = pasta / f"recap_{carimbo}_etapas.md"
        arquivo_etapas.write_text(etapas, encoding="utf-8")
        resultado["arquivo_etapas"] = str(arquivo_etapas)
    if formato == "roteiro":
        # O parser do Estúdio é a garantia de formato (o 7B desobedece às
        # vezes): o que se salva é exatamente o que o /podcast vai narrar.
        falas = estudio.parse_roteiro(bruto)
        # Capítulos por bloco: um por projeto ("## Projeto" no roteiro, que o
        # Estúdio lê e põe no notas.md do episódio).
        falas = capitulos_por_projeto(falas, [e.nome for e in estados])
        conteudo = estudio.roteiro_normalizado(falas) if falas else bruto
        arquivo = pasta / f"recap_roteiro_{carimbo}.txt"
        resultado.update(roteiro=conteudo, total_falas=len(falas))
    else:
        conteudo = bruto
        arquivo = pasta / f"recap_{carimbo}.md"
    arquivo.write_text(conteudo + "\n", encoding="utf-8")
    resultado.update(conteudo=conteudo, arquivo=str(arquivo))
    return resultado


ETAPAS_RECAP = ("Revisor", "Crítico", "Roteirista")


def _sem_acento(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texto.casefold())
        if unicodedata.category(c) != "Mn"
    )


def _apelidos(nome: str) -> list[str]:
    """Jeitos de o roteiro citar o projeto: "NexusCortex(NCX)" -> o nome
    inteiro, "NexusCortex", "NCX"; "S.E.A." também sem os pontos."""
    base, _, resto = nome.partition("(")
    candidatos = [nome, base, resto.rstrip(")")]
    candidatos += [c.replace(".", "") for c in candidatos]
    saida: list[str] = []
    for c in candidatos:
        c = _sem_acento(c.strip())
        if len(c) >= 3 and c not in saida:
            saida.append(c)
    return saida


def capitulos_por_projeto(falas: list, nomes: list[str]) -> list:
    """Um capítulo por projeto na revisão semanal, marcado por CÓDIGO.

    A fala que cita um projeto pela primeira vez abre o capítulo dele; as
    seguintes ficam nele até outro projeto novo aparecer. O que vem antes do
    primeiro projeto é a "Abertura". Citar de novo um projeto que já teve
    capítulo não reabre (o roteiro costuma voltar a eles no fechamento).
    Nenhum projeto citado: devolve as falas sem capítulo.
    """
    padroes = []
    for nome in nomes:
        apelidos = sorted(_apelidos(nome), key=len, reverse=True)
        if apelidos:
            rx = re.compile(r"(?<![\w])(?:" + "|".join(re.escape(a) for a in apelidos) + r")(?![\w])")
            padroes.append((nome.partition("(")[0].strip() or nome, rx))
    vistos: set[str] = set()
    atual = "Abertura"
    saida = []
    for fala in falas:
        texto = _sem_acento(fala.texto)
        novos = [(m.start(), titulo) for titulo, rx in padroes
                 if titulo not in vistos and (m := rx.search(texto))]
        if novos:
            atual = min(novos)[1]  # o citado primeiro na fala
            vistos.add(atual)
        saida.append(replace(fala, capitulo=atual))
    return saida if vistos else list(falas)  # nenhum projeto citado: sem capítulos


def relatorio_de_etapas(saida, nomes: list[str], tempos: dict[str, float], resumo: str) -> str:
    """Markdown com o tempo de cada etapa, a saída de cada agente e os dados
    da semana — para comparar o Revisor com o Crítico contra os commits.
    Vazio se a crew não devolveu as saídas por tarefa."""
    try:
        tarefas = list(getattr(saida, "tasks_output", None) or [])
    except Exception:
        tarefas = []
    if not tarefas and len(tempos) <= 1:
        return ""
    linhas = ["# Revisão semanal: etapas", "", "## Tempo de cada etapa", ""]
    linhas += [f"- {nome}: {segundos:.1f} s" for nome, segundos in tempos.items()]
    linhas.append(f"- total: {sum(tempos.values()):.1f} s")
    for indice, tarefa in enumerate(tarefas):
        nome = nomes[indice] if indice < len(nomes) else f"tarefa {indice + 1}"
        texto = main.limpar_saida(getattr(tarefa, "raw", "") or "")
        linhas += ["", f"## Saída do {nome}", "", texto or "(vazia)"]
    linhas += [
        "", "## Dados da semana (o que o Crítico recebeu)", "", "```", resumo, "```",
        "", "## Para conferir", "",
        "- Algum projeto aparece com progresso no Revisor que NÃO está nos dados acima?",
        "- O Crítico cortou isso? Algum corte foi indevido?",
        "- Nome de projeto trocado ou inventado sobreviveu?", "",
    ]
    return "\n".join(linhas)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Pela API: a revisão entra na fila de um job por vez (fila.py)
# ---------------------------------------------------------------------------
API_PADRAO = "http://127.0.0.1:8000"
INTERVALO_POLL_S = 5
ESPERA_MAX_S = 4 * 3600  # chute: fila cheia + recap longo; depois disso desiste de esperar


def api_base() -> str:
    return (os.environ.get("NCX_API") or API_PADRAO).rstrip("/")


def _http_json(url: str, corpo: dict | None = None, timeout: float = 10) -> dict:
    dados = json.dumps(corpo).encode("utf-8") if corpo is not None else None
    req = urllib.request.Request(
        url, data=dados, headers={"Content-Type": "application/json"},
        method="POST" if corpo is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def api_no_ar(base: str, http=_http_json) -> bool:
    """A API do Cortexus responde (e tem a fila)? Qualquer falha = não."""
    try:
        return isinstance(http(f"{base}/fila", None, 2), dict)
    except (OSError, ValueError):
        return False


def recap_pela_api(
    base: str,
    dias: int,
    formato: str,
    minutos: int,
    http=_http_json,
    dormir: Callable[[float], None] = time.sleep,
    relogio: Callable[[], float] = time.monotonic,
    avisar: Callable[[str], None] = print,
) -> dict:
    """POST /recap e acompanha o /status até concluir. Devolve o job final.
    Levanta ErroRecap em erro do job, recusa da API ou espera longa demais."""
    try:
        resp = http(f"{base}/recap", {"dias": dias, "formato": formato, "minutos": minutos})
    except urllib.error.HTTPError as erro:
        raise ErroRecap(f"a API recusou o recap: HTTP {erro.code}") from erro
    job_id = resp["job_id"]
    avisar(f"[Recap] Na fila da API (job {job_id[:8]}); acompanhando pelo /status.")
    limite = relogio() + ESPERA_MAX_S
    ultimo = None
    while relogio() < limite:
        try:
            job = http(f"{base}/status/{job_id}")
        except (OSError, ValueError):
            dormir(INTERVALO_POLL_S)
            continue  # falha pontual: tenta de novo
        estado = job.get("status")
        rotulo = (f"na fila, {job['na_frente']} job(s) na frente"
                  if estado == "na_fila" and job.get("na_frente") else estado)
        if rotulo != ultimo:
            avisar(f"[Recap] {rotulo}")
            ultimo = rotulo
        if estado == "concluido":
            return job
        if estado == "erro":
            raise ErroRecap(job.get("detalhe") or "o job falhou sem detalhe")
        dormir(INTERVALO_POLL_S)
    raise ErroRecap(f"o job {job_id} passou de {ESPERA_MAX_S // 3600} h sem concluir "
                    f"(continua na API: GET /status/{job_id})")


def main_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python recap.py",
        description="Revisão semanal dos projetos (R.E.C.A.P.) pela equipe local.",
    )
    parser.add_argument("--dias", type=int, default=7, help="janela em dias (padrão 7)")
    parser.add_argument("--roteiro", action="store_true",
                        help="sai como roteiro de podcast (Nome: fala) em vez de relatório")
    parser.add_argument("--minutos", type=int, default=5, help="duração-alvo do roteiro")
    parser.add_argument("--raiz", default=None,
                        help="pasta dos projetos (padrão: NCX_PROJETOS ou a pasta-mãe)")
    parser.add_argument("--so-coletar", action="store_true",
                        help="só mostra os dados coletados do git; não chama o Ollama")
    parser.add_argument("--local", action="store_true",
                        help="roda aqui mesmo, sem passar pela fila da API")
    args = parser.parse_args(argv)
    raiz = Path(args.raiz) if args.raiz else raiz_padrao()
    formato = "roteiro" if args.roteiro else "relatorio"

    try:
        if args.so_coletar:
            print(resumo_para_prompt(coletar_estado(raiz, args.dias), args.dias))
            return 0

        # A API usa a pasta configurada nela; com --raiz o recap roda aqui.
        base = api_base()
        if not args.local and not args.raiz and api_no_ar(base):
            res = recap_pela_api(base, args.dias, formato, args.minutos)
            res["arquivo"] = res.get("arquivo_salvo") or res.get("arquivo")
            _imprimir_fim(res, args.roteiro)
            return 0

        problema = main.diagnostico_ollama()
        if problema:
            print(f"[Recap] ERRO: {problema}")
            return 1
        medicao = gpu.verificar_gpu(main.OLLAMA_URL, main.MODELO_OLLAMA)
        print(f"[Recap] {medicao.mensagem}")
        if not medicao.ok:
            return 1
        res = gerar_recap(args.dias, formato, minutos=args.minutos, raiz=raiz)
    except ErroRecap as erro:
        print(f"[Recap] ERRO: {erro}")
        return 1

    _imprimir_fim(res, args.roteiro)
    return 0


def _imprimir_fim(res: dict, roteiro: bool) -> None:
    print(f"\n[Recap] Concluído! Arquivo salvo em: {res['arquivo']}")
    tempos = res.get("tempos") or {}
    if tempos:
        print("[Recap] Tempo por etapa: "
              + " | ".join(f"{nome} {seg:.0f}s" for nome, seg in tempos.items()))
    if res.get("arquivo_etapas"):
        print(f"[Recap] Saída de cada agente (Revisor x Crítico): {res['arquivo_etapas']}")
    if roteiro:
        print(f"[Recap] Para narrar: python podcast.py \"{res['arquivo']}\" --motor piper "
              f"--titulo \"Revisão semanal\" --album \"Revisão semanal\" --player")


if __name__ == "__main__":
    sys.exit(main_cli())
