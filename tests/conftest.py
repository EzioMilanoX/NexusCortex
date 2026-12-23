"""Ambiente comum da suíte: nada de tocar o Ollama nem o banco real.

Roda ANTES dos módulos de teste serem importados (o pytest carrega o
conftest primeiro), então vale também para o que acontece no import da api:
  - NCX_BANCO_JOBS aponta o histórico de jobs (storage.py) para uma pasta
    temporária, e não para output/jobs.sqlite3;
  - NCX_ALARME_GPU=0 desliga a medição de tok/s (gpu.py), que chamaria o
    Ollama de verdade se ele estivesse aberto na máquina. Os testes do
    alarme ligam de novo pelo parâmetro `ambiente`;
  - NCX_API aponta para uma porta fechada: o `recap.py` não acha a API e
    roda local, mesmo com o Cortexus de verdade aberto na 8000.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_PASTA = Path(tempfile.mkdtemp(prefix="ncx-testes-"))
os.environ["NCX_BANCO_JOBS"] = str(_PASTA / "jobs.sqlite3")
os.environ["NCX_ALARME_GPU"] = "0"
os.environ["NCX_API"] = "http://127.0.0.1:9"
os.environ.pop("NCX_PASTA_PLAYER", None)
