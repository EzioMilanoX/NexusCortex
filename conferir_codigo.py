"""Cortexus — o código .py que a agência gera é testado por código.

O Escritor tem a ferramenta de terminal, mas quase nunca a chama (medido, como
a leitura de página que o Pesquisador também ignorava). Então a conferência
sai da decisão do modelo e vira um passo fixo, depois do `escolher_saida`:

  1. `py_compile` — erro de sintaxe;
  2. `ruff check` só com as regras de bug de verdade (E9 sintaxe, F63/F7
     comparações e comandos inválidos, F82 nome indefinido) — estilo não
     conta. Se o ruff não estiver instalado, o passo é pulado e anotado;
  3. se o código tem `if __name__ == "__main__"`, roda com tempo limite numa
     PASTA TEMPORÁRIA (o que o script gravar some junto com ela), sem stdin
     e com `python -I` (não importa nada da pasta do projeto). Estourar o
     tempo NÃO é falha: servidor e laço de jogo não terminam sozinhos.

Se algum passo falhar, há UM único passe de correção: o código e o erro vão
para o LLM, a resposta é conferida de novo e fica a versão com menos
problemas. NCX_RODAR_CODIGO=0 desliga a execução (passo 3).
"""

from __future__ import annotations

import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

TEMPO_LIMITE = 15  # segundos para o script rodar
REGRAS_RUFF = "E9,F63,F7,F82"
MAX_ERRO_NO_PROMPT = 1500  # contexto de 8k: o erro entra com teto
MAX_CODIGO_NO_PROMPT = 9000
_RE_MAIN = re.compile(r"""^if\s+__name__\s*==\s*['"]__main__['"]\s*:""", re.MULTILINE)
_RE_BLOCO = re.compile(r"```[a-zA-Z0-9]*\n(.*?)\n```", re.DOTALL)

Corretor = Callable[[str], str]


@dataclass
class Resultado:
    codigo: str
    problemas: list[str] = field(default_factory=list)
    passos: list[str] = field(default_factory=list)
    corrigido: bool = False
    problemas_antes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problemas

    def como_dict(self) -> dict:
        return {
            "ok": self.ok,
            "problemas": self.problemas,
            "passos": self.passos,
            "corrigido": self.corrigido,
            "problemas_antes": self.problemas_antes,
        }


def rodar_ligado(ambiente: dict | None = None) -> bool:
    ambiente = os.environ if ambiente is None else ambiente
    return (ambiente.get("NCX_RODAR_CODIGO") or "1").strip().lower() not in {"0", "false", "nao", "não", "off"}


def _ruff() -> list[str] | None:
    """Comando do ruff: o binário no PATH ou `python -m ruff` se o módulo
    existir no Python atual. None se não houver ruff."""
    binario = shutil.which("ruff")
    if binario:
        return [binario]
    try:
        import ruff  # noqa: F401
    except ImportError:
        return None
    return [sys.executable, "-m", "ruff"]


def _curto(texto: str, limite: int = 600) -> str:
    texto = (texto or "").strip()
    return texto if len(texto) <= limite else texto[:limite] + " [...]"


def checar(codigo: str, *, rodar: bool | None = None, tempo_limite: int = TEMPO_LIMITE) -> tuple[list[str], list[str]]:
    """Confere o código. Devolve (problemas, passos feitos)."""
    rodar = rodar_ligado() if rodar is None else rodar
    problemas: list[str] = []
    passos: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ncx-codigo-") as pasta:
        arquivo = Path(pasta) / "gerado.py"
        arquivo.write_text(codigo, encoding="utf-8")

        try:
            py_compile.compile(str(arquivo), cfile=str(Path(pasta) / "gerado.pyc"), doraise=True)
            passos.append("py_compile ok")
        except py_compile.PyCompileError as erro:
            problemas.append(f"py_compile: {_curto(str(erro.msg))}")
            return problemas, passos + ["py_compile falhou"]

        ruff = _ruff()
        if ruff is None:
            passos.append("ruff ausente (pulado)")
        else:
            try:
                r = subprocess.run(
                    [*ruff, "check", "--isolated", "--no-cache", "--select", REGRAS_RUFF,
                     "--output-format", "concise", arquivo.name],
                    cwd=pasta, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=60, shell=False, stdin=subprocess.DEVNULL,
                )
                if r.returncode == 0:
                    passos.append("ruff ok")
                else:
                    linhas = [ln for ln in r.stdout.splitlines() if "gerado.py" in ln]
                    problemas.append("ruff: " + _curto("\n".join(linhas) or r.stdout or r.stderr))
                    passos.append("ruff achou problemas")
            except (OSError, subprocess.SubprocessError) as erro:
                passos.append(f"ruff não rodou ({erro})")

        if not _RE_MAIN.search(codigo):
            passos.append("sem if __name__ (não executado)")
        elif not rodar:
            passos.append("execução desligada (NCX_RODAR_CODIGO=0)")
        else:
            try:
                r = subprocess.run(
                    [sys.executable, "-I", arquivo.name],
                    cwd=pasta, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=tempo_limite, shell=False,
                    stdin=subprocess.DEVNULL,
                )
                if r.returncode == 0:
                    passos.append("execução ok")
                else:
                    problemas.append(f"execução (exit {r.returncode}): {_curto(r.stderr or r.stdout)}")
                    passos.append("execução falhou")
            except subprocess.TimeoutExpired:
                passos.append(f"execução passou de {tempo_limite}s (servidor ou laço?) — não conta como erro")
            except OSError as erro:
                passos.append(f"execução não rodou ({erro})")
    return problemas, passos


def prompt_correcao(codigo: str, problemas: list[str]) -> str:
    erro = "\n".join(problemas)[:MAX_ERRO_NO_PROMPT]
    return (
        "O código Python abaixo foi conferido automaticamente e falhou.\n"
        f"ERRO:\n{erro}\n\n"
        f"CÓDIGO:\n```python\n{codigo[:MAX_CODIGO_NO_PROMPT]}\n```\n\n"
        "Corrija SÓ o que causa o erro, sem mudar o que o programa faz. "
        "Responda APENAS com o código completo corrigido, num único bloco "
        "```python, sem explicação."
    )


def extrair_codigo(resposta: str) -> str:
    m = _RE_BLOCO.search(resposta or "")
    return (m.group(1) if m else (resposta or "")).strip()


def testar(codigo: str, corrigir: Corretor | None = None, *, rodar: bool | None = None) -> Resultado:
    """Confere; se falhar e houver `corrigir` (prompt -> resposta do LLM),
    faz um passe de correção e fica com a versão de menos problemas."""
    problemas, passos = checar(codigo, rodar=rodar)
    resultado = Resultado(codigo=codigo, problemas=problemas, passos=passos)
    if not problemas or corrigir is None:
        return resultado

    try:
        novo = extrair_codigo(corrigir(prompt_correcao(codigo, problemas)))
    except Exception as erro:
        resultado.passos.append(f"correção falhou ({erro})")
        return resultado
    if not novo or novo == codigo.strip():
        resultado.passos.append("correção não mudou o código")
        return resultado

    novos_problemas, novos_passos = checar(novo, rodar=rodar)
    if len(novos_problemas) < len(problemas):
        return Resultado(
            codigo=novo,
            problemas=novos_problemas,
            passos=["correção aplicada", *novos_passos],
            corrigido=True,
            problemas_antes=problemas,
        )
    resultado.passos.append("correção descartada (não resolveu)")
    return resultado
