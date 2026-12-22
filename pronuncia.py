"""Cortexus — dicionário de pronúncia do Estúdio de Podcast.

O Piper lê com as regras do português o que recebe: "commit" sai "cô-mi-ti",
"SQL" sai como palavra e "1.20.1" vira "mil e vinte ponto um". Este módulo
reescreve o texto de cada fala ANTES da síntese, a partir de um JSON
(`pronuncia.json`, ao lado deste arquivo), em quatro passos:

  1. termos do dicionário (siglas e termos ingleses), com limite de palavra;
  2. versões por extenso: "v0.11.0" -> "versão zero ponto onze ponto zero";
  3. CamelCase e snake_case quebrados: "gerar_podcast" -> "gerar podcast";
  4. o dicionário de novo, para os pedaços que o passo 3 soltou.

O roteiro salvo (roteiro.json) continua com o texto original: a troca vale
só para o que vai para a voz.

Por que limite de palavra em tudo: sem ele, a entrada "app" trocaria o meio
de "apparel" e "UI" trocaria o começo de "UIs" — a ressalva anotada no plano.
O limite usado é "não ter letra, dígito nem _ colado", o que inclui letras
acentuadas (o `\\b` do `re` já entende Unicode, mas a regra fica explícita).

`termos_desconhecidos` lista o que no roteiro tem cara de termo técnico e
ainda não está no dicionário: siglas em caixa alta, CamelCase, snake_case e
palavras com grafia de inglês (k, w, y, "sh", "th", final "ing"...). É uma
lista para conferir de ouvido, não uma verdade: nome próprio aparece nela.

Uso direto:
    python pronuncia.py roteiro.txt          # termos sem pronúncia no roteiro
    python pronuncia.py roteiro.txt --aplicar  # mostra o texto como a voz lê
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

ARQUIVO_PADRAO = Path(__file__).resolve().parent / "pronuncia.json"

# Limites de palavra explícitos (ver docstring do módulo).
_ANTES = r"(?<![\w])"
_DEPOIS = r"(?![\w])"

# Versão: com "v" na frente (v2, v0.11.0) ou com três ou quatro partes
# (1.20.1). Duas partes sem "v" ficam de fora: "2.404" é milhar em pt-BR e
# "1.5" é número com ponto, não versão. Número de milhar (todas as partes
# depois da primeira com três dígitos, "1.000.000") também fica de fora.
_RE_VERSAO = re.compile(
    _ANTES + r"(?P<v>[vV])?(?P<num>\d+(?:\.\d+){0,3})" + _DEPOIS
)
_RE_CAMEL = re.compile(r"(?<=[a-zà-ÿ])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-zà-ÿ])")
_RE_TOKEN = re.compile(r"[\w.]+")
_RE_SIGLA = re.compile(r"^[A-Z][A-Z0-9]{1,6}$")
_RE_CAMEL_TOKEN = re.compile(r"^[A-Za-z]*[a-z][A-Z][A-Za-z]*$")
# Grafias que o português quase não tem: candidatas a termo inglês.
_RE_GRAFIA_INGLESA = re.compile(
    r"(k|w|y|sh|th|ck|ee|oo|ing$|tion$|ght|^ph)", re.IGNORECASE
)

_UNIDADES = (
    "zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito",
    "nove", "dez", "onze", "doze", "treze", "catorze", "quinze", "dezesseis",
    "dezessete", "dezoito", "dezenove",
)
_DEZENAS = (
    "", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta",
    "oitenta", "noventa",
)
_CENTENAS = (
    "", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos",
    "seiscentos", "setecentos", "oitocentos", "novecentos",
)


def numero_por_extenso(n: int) -> str:
    """Inteiro de 0 a 999.999 por extenso em pt-BR.

    Usa o `num2words` quando ele está instalado (não é dependência do
    projeto); sem ele, esta versão curta cobre o que aparece numa versão de
    software. Acima do teto devolve os dígitos, que o Piper lê sozinho.
    """
    try:
        from num2words import num2words  # opcional

        return num2words(n, lang="pt_BR")
    except ImportError:
        pass
    if n < 0 or n > 999_999:
        return str(n)
    if n < 20:
        return _UNIDADES[n]
    if n < 100:
        dezena, unidade = divmod(n, 10)
        return _DEZENAS[dezena] + (f" e {_UNIDADES[unidade]}" if unidade else "")
    if n < 1000:
        if n == 100:
            return "cem"
        centena, resto = divmod(n, 100)
        return _CENTENAS[centena] + (f" e {numero_por_extenso(resto)}" if resto else "")
    milhar, resto = divmod(n, 1000)
    cabeca = "mil" if milhar == 1 else f"{numero_por_extenso(milhar)} mil"
    if not resto:
        return cabeca
    liga = " e " if resto < 100 or resto % 100 == 0 else " "
    return cabeca + liga + numero_por_extenso(resto)


def _eh_milhar(partes: list[str]) -> bool:
    return all(len(p) == 3 for p in partes[1:])


def _versao_por_extenso(m: re.Match) -> str:
    partes = m.group("num").split(".")
    com_v = bool(m.group("v"))
    if not com_v and (len(partes) < 3 or _eh_milhar(partes)):
        return m.group(0)
    falado = " ponto ".join(numero_por_extenso(int(p)) for p in partes)
    return f"versão {falado}" if com_v else falado


def _quebrar_identificador(m: re.Match) -> str:
    token = m.group(0)
    if "_" in token.strip("_"):
        token = " ".join(p for p in token.split("_") if p)
    if _RE_CAMEL_TOKEN.match(token.replace(" ", "")):
        token = _RE_CAMEL.sub(" ", token)
    return token


# Só identificadores: CamelCase (minúscula seguida de maiúscula) ou com "_"
# entre letras. Palavra comum e sigla pura não casam.
_RE_IDENTIFICADOR = re.compile(
    _ANTES + r"(?:[A-Za-z]+_[A-Za-z_]+|[A-Za-z]*[a-z][A-Z][A-Za-z]*)" + _DEPOIS
)


class Dicionario:
    """Termos -> como a voz deve dizer. Siglas casam com caixa exata;
    os demais termos, sem diferenciar caixa."""

    def __init__(self, siglas: dict[str, str] | None = None, termos: dict[str, str] | None = None) -> None:
        self.siglas = dict(siglas or {})
        self.termos = {k.lower(): v for k, v in (termos or {}).items()}
        self._re_siglas = self._compilar(self.siglas, 0)
        self._re_termos = self._compilar(self.termos, re.IGNORECASE)

    @staticmethod
    def _compilar(mapa: dict[str, str], flags: int) -> re.Pattern | None:
        if not mapa:
            return None
        # Mais longo primeiro: "pull request" antes de "pull".
        chaves = sorted(mapa, key=len, reverse=True)
        alternativas = "|".join(re.escape(c) for c in chaves)
        return re.compile(_ANTES + f"(?:{alternativas})" + _DEPOIS, flags)

    def conhece(self, termo: str) -> bool:
        return termo in self.siglas or termo.lower() in self.termos

    def trocar(self, texto: str) -> str:
        if self._re_siglas is not None:
            texto = self._re_siglas.sub(lambda m: self.siglas[m.group(0)], texto)
        if self._re_termos is not None:
            texto = self._re_termos.sub(lambda m: self.termos[m.group(0).lower()], texto)
        return texto


def carregar_dicionario(caminho: Path | None = None) -> Dicionario:
    """Lê o JSON ({"siglas": {...}, "termos": {...}}). Arquivo ausente vira
    dicionário vazio: o estúdio funciona sem ele, só pronuncia pior."""
    caminho = Path(caminho) if caminho else ARQUIVO_PADRAO
    if not caminho.is_file():
        return Dicionario()
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    return Dicionario(dados.get("siglas"), dados.get("termos"))


@lru_cache(maxsize=1)
def dicionario_padrao() -> Dicionario:
    return carregar_dicionario()


def aplicar(texto: str, dicionario: Dicionario | None = None) -> str:
    """Texto da fala -> texto que a voz deve ler."""
    dic = dicionario if dicionario is not None else dicionario_padrao()
    texto = dic.trocar(texto)
    texto = _RE_VERSAO.sub(_versao_por_extenso, texto)
    texto = _RE_IDENTIFICADOR.sub(_quebrar_identificador, texto)
    return dic.trocar(texto)


def _candidato(token: str) -> bool:
    if len(token) < 2 or token.isdigit():
        return False
    if _RE_SIGLA.match(token) or _RE_CAMEL_TOKEN.match(token):
        return True
    if "_" in token.strip("_"):
        return True
    return token.isascii() and token.isalpha() and bool(_RE_GRAFIA_INGLESA.search(token))


def termos_desconhecidos(textos: Iterable[str], dicionario: Dicionario | None = None) -> list[str]:
    """Termos com cara de técnico/inglês que o dicionário ainda não cobre,
    na ordem em que aparecem (sem repetir)."""
    dic = dicionario if dicionario is not None else dicionario_padrao()
    vistos: dict[str, None] = {}
    for texto in textos:
        # Tira primeiro o que o dicionário já cobre (inclusive termos de
        # duas palavras, como "pull request").
        restante = dic.trocar(texto)
        for bruto in _RE_TOKEN.findall(restante):
            token = bruto.strip("._")
            if not token or dic.conhece(token) or not _candidato(token):
                continue
            # Identificador (CamelCase/snake_case) é quebrado antes da voz:
            # o que importa são os PEDAÇOS que ainda não têm pronúncia.
            pedacos = [p for p in _RE_CAMEL.sub(" ", token.replace("_", " ")).split() if p]
            if len(pedacos) > 1:
                for pedaco in pedacos:
                    if not dic.conhece(pedaco) and _candidato(pedaco):
                        vistos.setdefault(pedaco, None)
                continue
            vistos.setdefault(token, None)
    return list(vistos)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python pronuncia.py",
        description="Confere a pronúncia de um roteiro contra o pronuncia.json.",
    )
    parser.add_argument("roteiro", help="arquivo de texto do roteiro (ou '-' p/ stdin)")
    parser.add_argument("--aplicar", action="store_true",
                        help="mostra o roteiro como a voz vai ler")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    texto = sys.stdin.read() if args.roteiro == "-" else Path(args.roteiro).read_text(encoding="utf-8")
    if args.aplicar:
        print("\n".join(aplicar(linha) for linha in texto.splitlines()))
        return 0
    faltam = termos_desconhecidos(texto.splitlines())
    if not faltam:
        print("[Pronúncia] Nenhum termo novo: tudo coberto pelo pronuncia.json.")
        return 0
    print(f"[Pronúncia] {len(faltam)} termo(s) sem entrada no pronuncia.json:")
    for termo in faltam:
        print(f"  - {termo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
