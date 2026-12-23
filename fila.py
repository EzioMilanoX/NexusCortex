"""Fila de um job por vez: dois jobs juntos disputam a GPU e ficam os dois lentos.

Cada endpoint de job (/agencia, /podcast, /podcast/roteiro, /recap, /critica)
põe o trabalho na fila e agenda um `drenar()` como BackgroundTask. Só um
`drenar()` consome por vez (trava não bloqueante): os outros voltam na hora,
e quem está consumindo pega os itens que chegarem enquanto roda. Assim:

  - nenhuma thread do threadpool fica parada esperando a vez (o /status e as
    rotas síncronas continuam respondendo com dez jobs na fila);
  - a ordem é a de chegada (FIFO);
  - no TestClient, que roda a BackgroundTask antes de devolver a resposta, o
    job termina dentro do POST, como antes.

A posição na fila sai em `posicao()` (1 = o próximo) e `na_frente()` (os que
esperam antes dele mais o que está rodando), e o /status mostra as duas.
"""

from __future__ import annotations

import threading
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class _Item:
    job_id: str
    funcao: Callable
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)


class FilaSerial:
    """FIFO com um consumidor por vez (ver o módulo)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._consumidor = threading.Lock()
        self._itens: deque[_Item] = deque()
        self._rodando: str | None = None

    def enfileirar(self, job_id: str, funcao: Callable, *args, **kwargs) -> int:
        """Põe o job no fim da fila e devolve a posição dele (1 = o próximo)."""
        with self._lock:
            self._itens.append(_Item(job_id, funcao, args, kwargs))
            return len(self._itens)

    def posicao(self, job_id: str) -> int | None:
        """1 = o próximo a rodar; None se o job não está esperando."""
        with self._lock:
            for i, item in enumerate(self._itens, start=1):
                if item.job_id == job_id:
                    return i
        return None

    def na_frente(self, job_id: str) -> int | None:
        """Quantos jobs vêm antes deste (os que esperam + o que está rodando)."""
        with self._lock:
            for i, item in enumerate(self._itens):
                if item.job_id == job_id:
                    return i + (1 if self._rodando else 0)
        return None

    def estado(self) -> dict:
        with self._lock:
            return {"rodando": self._rodando, "esperando": [i.job_id for i in self._itens]}

    def _proximo(self) -> _Item | None:
        with self._lock:
            if not self._itens:
                self._rodando = None
                return None
            item = self._itens.popleft()
            self._rodando = item.job_id
            return item

    def drenar(self) -> None:
        """Roda os jobs da fila, um por vez, até ela esvaziar.

        Se outro `drenar()` já está consumindo, volta na hora: ele pega o que
        foi enfileirado. Depois de soltar a trava confere de novo, porque um
        item pode ter chegado entre o último `_proximo()` e a soltura.
        """
        while True:
            if not self._consumidor.acquire(blocking=False):
                return
            try:
                while (item := self._proximo()) is not None:
                    try:
                        item.funcao(*item.args, **item.kwargs)
                    except Exception:  # o job trata os próprios erros; isto é o para-quedas
                        traceback.print_exc()
            finally:
                with self._lock:
                    self._rodando = None
                self._consumidor.release()
            with self._lock:
                if not self._itens:
                    return
