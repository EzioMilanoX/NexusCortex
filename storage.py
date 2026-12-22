"""Cortexus — histórico de jobs em SQLite (sobrevive a reinício da API).

O registro de jobs da API vive num dict em memória: reiniciar o servidor
apagava tudo, e o "3 a 10 min por pedido" do README era chute. Este módulo
grava, num banco SQLite em modo WAL:

  - `jobs`:   um por job (tipo, tema, situação, criado/terminado, tok/s da
              medição de GPU, arquivo entregue, detalhe do erro);
  - `etapas`: cada troca de etapa do job (nome, início, fim, arquivo).

Grava SÓ nas trocas de etapa (e no fim), nunca por token ou por segundo — são
poucas escritas por job. Um job que estava rodando quando a API caiu vira
"interrompido" na próxima abertura do banco, com a etapa aberta fechada
naquele momento.

Retomar o pipeline do meio fica para depois (ressalva do plano): por ora o
banco só registra.

O banco fica em output/jobs.sqlite3 (o git ignora); NCX_BANCO_JOBS troca o
caminho (a suíte de testes aponta para uma pasta temporária).
"""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

CAMINHO_PADRAO = Path(__file__).resolve().parent / "output" / "jobs.sqlite3"
FINAIS = frozenset({"concluido", "erro", "interrompido"})

_ESQUEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id       TEXT PRIMARY KEY,
    tipo         TEXT NOT NULL,
    tema         TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL,
    criado_em    TEXT NOT NULL,
    terminado_em TEXT,
    tok_s        REAL,
    arquivo      TEXT,
    detalhe      TEXT
);
CREATE TABLE IF NOT EXISTS etapas (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id  TEXT NOT NULL REFERENCES jobs(job_id),
    nome    TEXT NOT NULL,
    inicio  TEXT NOT NULL,
    fim     TEXT,
    arquivo TEXT
);
CREATE INDEX IF NOT EXISTS etapas_job ON etapas(job_id);
"""


def caminho_padrao() -> Path:
    bruto = os.environ.get("NCX_BANCO_JOBS", "").strip()
    return Path(bruto) if bruto else CAMINHO_PADRAO


def _agora() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _segundos(inicio: str | None, fim: str | None) -> float | None:
    if not inicio or not fim:
        return None
    return (datetime.fromisoformat(fim) - datetime.fromisoformat(inicio)).total_seconds()


class BancoJobs:
    """Uma conexão por processo, protegida por lock (a API roda os jobs no
    threadpool do Starlette)."""

    def __init__(self, caminho: Path | str | None = None) -> None:
        self.caminho = Path(caminho) if caminho else caminho_padrao()
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(str(self.caminho), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        with self._lock, self._con:
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.execute("PRAGMA synchronous=NORMAL")
            self._con.executescript(_ESQUEMA)
        self.interrompidos = self.marcar_interrompidos()

    def fechar(self) -> None:
        with self._lock:
            self._con.close()

    # ------------------------------------------------------------------ escrita
    def novo_job(self, job_id: str, tipo: str, tema: str, criado_em: str | None = None) -> None:
        quando = criado_em or _agora()
        with self._lock, self._con:
            self._con.execute(
                "INSERT OR REPLACE INTO jobs (job_id, tipo, tema, status, criado_em) "
                "VALUES (?, ?, ?, 'na_fila', ?)",
                (job_id, tipo, tema, quando),
            )
            self._con.execute(
                "INSERT INTO etapas (job_id, nome, inicio) VALUES (?, 'na_fila', ?)",
                (job_id, quando),
            )

    def trocar_etapa(
        self,
        job_id: str,
        nome: str,
        *,
        quando: str | None = None,
        status: str | None = None,
        arquivo: str | None = None,
        detalhe: str | None = None,
    ) -> None:
        """Fecha a etapa aberta e abre `nome`. Status final fecha o job."""
        quando = quando or _agora()
        status = status or nome
        with self._lock, self._con:
            self._con.execute(
                "UPDATE etapas SET fim = ? WHERE job_id = ? AND fim IS NULL", (quando, job_id)
            )
            if status in FINAIS:
                self._con.execute(
                    "UPDATE jobs SET status = ?, terminado_em = ?, "
                    "arquivo = COALESCE(?, arquivo), detalhe = COALESCE(?, detalhe) "
                    "WHERE job_id = ?",
                    (status, quando, arquivo, detalhe, job_id),
                )
            else:
                self._con.execute(
                    "INSERT INTO etapas (job_id, nome, inicio, arquivo) VALUES (?, ?, ?, ?)",
                    (job_id, nome, quando, arquivo),
                )
                self._con.execute(
                    "UPDATE jobs SET status = ? WHERE job_id = ?", (status, job_id)
                )

    def anotar(self, job_id: str, *, tok_s: float | None = None, arquivo: str | None = None) -> None:
        """Dados que chegam no meio do job (tok/s medido, arquivo parcial)."""
        with self._lock, self._con:
            if tok_s is not None:
                self._con.execute("UPDATE jobs SET tok_s = ? WHERE job_id = ?", (tok_s, job_id))
            if arquivo:
                self._con.execute(
                    "UPDATE etapas SET arquivo = ? WHERE job_id = ? AND fim IS NULL",
                    (arquivo, job_id),
                )
                self._con.execute(
                    "UPDATE jobs SET arquivo = ? WHERE job_id = ?", (arquivo, job_id)
                )

    def marcar_interrompidos(self, quando: str | None = None) -> int:
        """Job sem fim quando o banco abre = a API caiu no meio dele."""
        quando = quando or _agora()
        with self._lock, self._con:
            abertos = [
                r["job_id"]
                for r in self._con.execute(
                    "SELECT job_id FROM jobs WHERE status NOT IN ('concluido', 'erro', 'interrompido')"
                )
            ]
            for job_id in abertos:
                self._con.execute(
                    "UPDATE etapas SET fim = ? WHERE job_id = ? AND fim IS NULL", (quando, job_id)
                )
                self._con.execute(
                    "UPDATE jobs SET status = 'interrompido', terminado_em = ?, "
                    "detalhe = COALESCE(detalhe, 'a API parou no meio do job') WHERE job_id = ?",
                    (quando, job_id),
                )
        return len(abertos)

    # ------------------------------------------------------------------ leitura
    def job(self, job_id: str) -> dict | None:
        with self._lock:
            linha = self._con.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if linha is None:
                return None
            etapas = self._con.execute(
                "SELECT nome, inicio, fim, arquivo FROM etapas WHERE job_id = ? ORDER BY id",
                (job_id,),
            ).fetchall()
        dados = dict(linha)
        dados["duracao_s"] = _segundos(dados["criado_em"], dados["terminado_em"])
        dados["etapas"] = [
            {**dict(e), "duracao_s": _segundos(e["inicio"], e["fim"])} for e in etapas
        ]
        dados["do_historico"] = True
        return dados

    def historico(self, limite: int = 20) -> list[dict]:
        with self._lock:
            linhas = self._con.execute(
                "SELECT * FROM jobs ORDER BY criado_em DESC, rowid DESC LIMIT ?", (limite,)
            ).fetchall()
        return [
            {**dict(r), "duracao_s": _segundos(r["criado_em"], r["terminado_em"])}
            for r in linhas
        ]

    def estatisticas(self) -> list[dict]:
        """Por tipo de job concluído: quantos, média, mínimo e máximo em
        segundos, e o tok/s médio. É o número que substitui o chute."""
        with self._lock:
            linhas = self._con.execute(
                "SELECT tipo, criado_em, terminado_em, tok_s FROM jobs "
                "WHERE status = 'concluido' AND terminado_em IS NOT NULL"
            ).fetchall()
        por_tipo: dict[str, list] = {}
        for r in linhas:
            por_tipo.setdefault(r["tipo"], []).append(
                (_segundos(r["criado_em"], r["terminado_em"]), r["tok_s"])
            )
        saida = []
        for tipo, itens in sorted(por_tipo.items()):
            duracoes = [d for d, _ in itens if d is not None]
            toks = [t for _, t in itens if t is not None]
            saida.append({
                "tipo": tipo,
                "jobs": len(itens),
                "media_s": round(sum(duracoes) / len(duracoes), 1) if duracoes else None,
                "min_s": min(duracoes) if duracoes else None,
                "max_s": max(duracoes) if duracoes else None,
                "tok_s_medio": round(sum(toks) / len(toks), 1) if toks else None,
            })
        return saida
