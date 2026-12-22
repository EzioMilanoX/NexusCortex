"""Cortexus — citação com ID curto, conferida por código.

Antes, o dossiê citava a URL inteira (15 a 25 tokens cada, num contexto de
8k) e ninguém conferia se a fonte citada existia. Agora:

  1. A `busca_web` e a `ler_pagina_web` (main.py) registram cada trecho aqui
     e o entregam ao modelo com um ID curto: "[S1]", "[S2]"... (~3 tokens).
     A mesma URL ganha sempre o mesmo ID.
  2. Depois do Revisor, `conferir()` passa pelo texto final: todo ID citado
     precisa existir entre as fontes que ESTE job registrou. ID inventado
     ganha a marca "[S9 — fonte inexistente]". Uma seção "Fontes" com a URL
     de cada ID citado é acrescentada no fim, montada pelo código.
  3. Opcional (NCX_CONFERIR_LASTRO=1): com o `nomic-embed-text` do Ollama, a
     frase que cita [Sn] é comparada aos pedaços do trecho Sn; abaixo do
     limiar, ganha a marca "[sem lastro em Sn]".

Marcar em vez de apagar, de propósito (ressalva do plano): frase que junta
duas fontes dá falso positivo na similaridade. O LIMIAR é um chute até o
banco de avaliação existir — por isso a conferência por similaridade nasce
desligada; a conferência de ID é só código e vale sempre.

Este módulo não importa o main.py (CrewAI): é puro e rápido de testar.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

MODELO_EMBED = "nomic-embed-text"
LIMIAR_LASTRO = 0.55  # chute: calibrar no banco de avaliação
TAMANHO_PEDACO = 400  # caracteres por pedaço do trecho na comparação
MAX_FONTES = 1000     # teto do registro em memória (o mais antigo sai)
MARCA_INEXISTENTE = "fonte inexistente"
MARCA_SEM_LASTRO = "sem lastro em"

# "[S1]" ou "[S1, S3]" / "[S1; S3]". Nada de "[1]" (isso é nota de rodapé
# da Wikipédia, que o _enxugar_pagina já tira).
_RE_CITACAO = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_RE_ID = re.compile(r"S\d+")
_RE_FRASE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")

Embedder = Callable[[Sequence[str]], list[list[float]]]


@dataclass(frozen=True)
class Fonte:
    id: str
    url: str
    trecho: str
    numero: int


class RegistroFontes:
    """IDs crescentes no processo inteiro. Cada job guarda o `marco()` do
    início e confere só contra as fontes que foram entregues ao modelo dali
    em diante (registradas ou reusadas)."""

    def __init__(self, maximo: int = MAX_FONTES) -> None:
        self._lock = threading.Lock()
        self._por_id: dict[str, Fonte] = {}
        self._por_url: dict[str, str] = {}
        self._uso: dict[str, int] = {}  # id -> momento da última entrega
        self._contador = 0
        self._momento = 0
        self._maximo = maximo

    def marco(self) -> int:
        with self._lock:
            return self._momento

    def registrar(self, url: str, trecho: str) -> str:
        url = (url or "").strip()
        with self._lock:
            self._momento += 1
            existente = self._por_url.get(url)
            if existente and existente in self._por_id:
                antiga = self._por_id[existente]
                # Mesmo ID, mas guarda o trecho mais longo (a leitura da
                # página traz mais texto que o resumo da busca).
                if len(trecho) > len(antiga.trecho):
                    self._por_id[existente] = Fonte(existente, url, trecho, antiga.numero)
                self._uso[existente] = self._momento
                return existente
            self._contador += 1
            fonte = Fonte(f"S{self._contador}", url, trecho, self._contador)
            self._por_id[fonte.id] = fonte
            self._por_url[url] = fonte.id
            self._uso[fonte.id] = self._momento
            while len(self._por_id) > self._maximo:
                velho = next(iter(self._por_id))
                self._por_url.pop(self._por_id.pop(velho).url, None)
                self._uso.pop(velho, None)
            return fonte.id

    def fontes_desde(self, marco: int) -> dict[str, Fonte]:
        """Fontes entregues ao modelo depois do marco. Uma URL que já tinha
        ID antes e foi reusada neste job também conta (o ID é o mesmo)."""
        with self._lock:
            return {i: f for i, f in self._por_id.items() if self._uso.get(i, 0) > marco}

    def todas(self) -> dict[str, Fonte]:
        with self._lock:
            return dict(self._por_id)


REGISTRO = RegistroFontes()


# ---------------------------------------------------------------------------
# Similaridade (opcional)
# ---------------------------------------------------------------------------
def lastro_ligado(ambiente: dict | None = None) -> bool:
    ambiente = os.environ if ambiente is None else ambiente
    return (ambiente.get("NCX_CONFERIR_LASTRO") or "").strip().lower() in {"1", "true", "sim", "on"}


def embed_ollama(textos: Sequence[str], url: str = "http://localhost:11434") -> list[list[float]]:
    """Vetores do nomic-embed-text pelo /api/embed do Ollama."""
    corpo = json.dumps({"model": MODELO_EMBED, "input": list(textos)}).encode("utf-8")
    requisicao = urllib.request.Request(
        f"{url}/api/embed", data=corpo, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(requisicao, timeout=120) as resposta:
        return json.load(resposta)["embeddings"]


def cosseno(a: Sequence[float], b: Sequence[float]) -> float:
    pa = math.sqrt(sum(x * x for x in a))
    pb = math.sqrt(sum(x * x for x in b))
    if not pa or not pb:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (pa * pb)


def _pedacos(trecho: str, tamanho: int = TAMANHO_PEDACO) -> list[str]:
    trecho = " ".join(trecho.split())
    return [trecho[i : i + tamanho] for i in range(0, len(trecho), tamanho)] or [""]


# ---------------------------------------------------------------------------
# Conferência
# ---------------------------------------------------------------------------
@dataclass
class Conferencia:
    texto: str
    citadas: list[str] = field(default_factory=list)
    inexistentes: list[str] = field(default_factory=list)
    sem_lastro: list[str] = field(default_factory=list)  # frases marcadas
    lastro_conferido: bool = False

    def como_dict(self) -> dict:
        return {
            "citadas": self.citadas,
            "inexistentes": self.inexistentes,
            "sem_lastro": self.sem_lastro,
            "lastro_conferido": self.lastro_conferido,
        }


def _ordem(i: str) -> int:
    return int(i[1:])


def conferir(
    texto: str,
    fontes: dict[str, Fonte],
    *,
    embed: Embedder | None = None,
    limiar: float = LIMIAR_LASTRO,
) -> Conferencia:
    """Marca ID inexistente, (com `embed`) marca frase sem lastro e
    acrescenta a seção de fontes. Nunca apaga texto do modelo."""
    citadas: dict[str, None] = {}
    inexistentes: dict[str, None] = {}

    def marcar_ids(m: re.Match) -> str:
        ids = _RE_ID.findall(m.group(1))
        partes = []
        for i in ids:
            citadas.setdefault(i, None)
            if i in fontes:
                partes.append(i)
            else:
                inexistentes.setdefault(i, None)
                partes.append(f"{i} — {MARCA_INEXISTENTE}")
        return "[" + ", ".join(partes) + "]"

    marcado = _RE_CITACAO.sub(marcar_ids, texto)
    conf = Conferencia(
        texto=marcado,
        citadas=sorted(citadas, key=_ordem),
        inexistentes=sorted(inexistentes, key=_ordem),
    )
    if not citadas:
        return conf

    if embed is not None:
        conf.texto = _marcar_sem_lastro(conf, fontes, embed, limiar)

    validas = [i for i in conf.citadas if i in fontes]
    if validas:
        linhas = "\n".join(f"- [{i}] {fontes[i].url}" for i in validas)
        conf.texto = conf.texto.rstrip() + f"\n\n## Fontes\n\n{linhas}\n"
    return conf


def _marcar_sem_lastro(conf: Conferencia, fontes: dict[str, Fonte], embed: Embedder, limiar: float) -> str:
    """Compara cada frase que cita fonte válida com os pedaços do trecho."""
    frases: list[tuple[re.Match, list[str]]] = []
    for m in _RE_FRASE.finditer(conf.texto):
        ids = [i for c in _RE_CITACAO.finditer(m.group(0)) for i in _RE_ID.findall(c.group(1)) if i in fontes]
        if ids:
            frases.append((m, list(dict.fromkeys(ids))))
    if not frases:
        return conf.texto
    try:
        pedacos_por_id = {i: _pedacos(fontes[i].trecho) for _, ids in frases for i in ids}
        lista_pedacos = [(i, p) for i, ps in pedacos_por_id.items() for p in ps]
        limpas = [_RE_CITACAO.sub("", m.group(0)).strip() for m, _ in frases]
        vetores = embed(limpas + [p for _, p in lista_pedacos])
    except Exception:
        return conf.texto  # sem embedder (Ollama fora): só a conferência de ID vale
    conf.lastro_conferido = True
    v_frases = vetores[: len(limpas)]
    v_pedacos = vetores[len(limpas) :]

    saida = conf.texto
    # De trás para frente, para os índices das frases anteriores não mudarem.
    for (m, ids), vetor, limpa in reversed(list(zip(frases, v_frases, limpas))):
        sem = []
        for i in ids:
            melhor = max(
                (cosseno(vetor, vp) for (dono, _), vp in zip(lista_pedacos, v_pedacos) if dono == i),
                default=0.0,
            )
            if melhor < limiar:
                sem.append(i)
        if sem:
            conf.sem_lastro.insert(0, limpa)
            marca = f" [{MARCA_SEM_LASTRO} {', '.join(sem)}]"
            fim = m.end()
            saida = saida[:fim] + marca + saida[fim:]
    return saida
