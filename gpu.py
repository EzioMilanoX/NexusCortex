"""Cortexus — alarme de GPU lenta (antes de começar um job).

O caso que motivou: um job que leva ~2,5 min levou 62. A GPU estava num
estado de energia baixo (ou o modelo tinha transbordado para a CPU) e nada
avisou — o job só "demorou". Antes de gastar minutos, este módulo mede:

  1. VELOCIDADE: um pedido de 20 tokens ao Ollama. A conta usa o
     `eval_count / eval_duration` que o próprio Ollama devolve — só a
     geração, sem o carregamento do modelo e sem a leitura do prompt (é o
     "contar só depois do primeiro token").
  2. PSTATE da placa (P0 = desempenho máximo ... P8 = economia), pelo
     `nvidia-ml-py` se estiver instalado, senão pelo `nvidia-smi`. Só entra
     na mensagem: ajuda a entender o porquê, não decide nada.

Abaixo do limite, descarrega o modelo (`keep_alive: 0`), aquece de novo e
mede outra vez. Se continuar lento, o job NÃO começa e a mensagem diz o que
foi medido.

O limite (10 tok/s) é um chute: o qwen2.5 7B nesta placa faz bem mais que
isso, e transbordar para a CPU cai para poucos tok/s. Ajuste com
NCX_TOK_S_MIN depois de ver alguns números reais (o banco de jobs guarda o
tok/s de cada job). NCX_ALARME_GPU=0 desliga a medição.

Este módulo não importa o main.py (que puxa o CrewAI): recebe a URL e o
modelo de quem chama.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass

LIMITE_TOK_S = 10.0
TOKENS_TESTE = 20
PROMPT_TESTE = "Conte de um a trinta, por extenso, separando por vírgulas."
_DESLIGADO = frozenset({"0", "false", "nao", "não", "n", "no", "off"})

Post = Callable[[str, dict, float], dict]


@dataclass
class Medicao:
    ok: bool
    mensagem: str
    tok_s: float | None = None
    pstate: str | None = None
    recarregou: bool = False

    def como_dict(self) -> dict:
        return asdict(self)


def alarme_ligado(ambiente: dict | None = None) -> bool:
    ambiente = os.environ if ambiente is None else ambiente
    return (ambiente.get("NCX_ALARME_GPU") or "1").strip().lower() not in _DESLIGADO


def limite_tok_s(ambiente: dict | None = None) -> float:
    ambiente = os.environ if ambiente is None else ambiente
    try:
        return float(ambiente.get("NCX_TOK_S_MIN") or LIMITE_TOK_S)
    except ValueError:
        return LIMITE_TOK_S


def _post(url: str, corpo: dict, timeout: float) -> dict:
    dados = json.dumps(corpo).encode("utf-8")
    requisicao = urllib.request.Request(
        url, data=dados, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(requisicao, timeout=timeout) as resposta:
        return json.load(resposta)


def medir_tok_s(url: str, modelo: str, *, tokens: int = TOKENS_TESTE, post: Post = _post) -> float | None:
    """tok/s da geração (sem carga e sem prompt). None se não deu para medir."""
    try:
        r = post(
            f"{url}/api/generate",
            {
                "model": modelo,
                "prompt": PROMPT_TESTE,
                "stream": False,
                "options": {"num_predict": tokens, "temperature": 0},
            },
            300.0,  # a primeira chamada carrega o modelo na VRAM
        )
    except (OSError, urllib.error.URLError, ValueError):
        return None
    contagem = r.get("eval_count") or 0
    duracao_ns = r.get("eval_duration") or 0
    if contagem <= 0 or duracao_ns <= 0:
        return None
    return contagem / (duracao_ns / 1e9)


def descarregar(url: str, modelo: str, *, post: Post = _post) -> bool:
    """Tira o modelo da memória (`keep_alive: 0`). True se o Ollama aceitou."""
    try:
        post(f"{url}/api/generate", {"model": modelo, "keep_alive": 0}, 60.0)
        return True
    except (OSError, urllib.error.URLError, ValueError):
        return False


def ler_pstate() -> str | None:
    """'P0'...'P12' da primeira GPU NVIDIA, ou None se não houver como ler."""
    try:
        import pynvml  # pacote nvidia-ml-py (opcional)

        pynvml.nvmlInit()
        try:
            alca = pynvml.nvmlDeviceGetHandleByIndex(0)
            return f"P{pynvml.nvmlDeviceGetPerformanceState(alca)}"
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    binario = shutil.which("nvidia-smi")
    if not binario:
        return None
    try:
        saida = subprocess.run(
            [binario, "--query-gpu=pstate", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, shell=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    linha = (saida.stdout or "").strip().splitlines()
    return linha[0].strip() if saida.returncode == 0 and linha else None


def verificar_gpu(
    url: str,
    modelo: str,
    *,
    limite: float | None = None,
    post: Post = _post,
    pstate: Callable[[], str | None] = ler_pstate,
    ambiente: dict | None = None,
) -> Medicao:
    """Mede, tenta recarregar uma vez e decide se o job pode começar."""
    if not alarme_ligado(ambiente):
        return Medicao(True, "Alarme de GPU desligado (NCX_ALARME_GPU=0).")
    limite = limite_tok_s(ambiente) if limite is None else limite

    tok_s = medir_tok_s(url, modelo, post=post)
    if tok_s is None:
        # Sem medição não há o que alarmar: o diagnóstico do Ollama é quem
        # barra servidor fora do ar. Melhor rodar do que travar por falta
        # de número.
        return Medicao(True, "Não consegui medir a velocidade da GPU; seguindo.")
    if tok_s >= limite:
        return Medicao(True, f"GPU ok: {tok_s:.1f} tok/s.", tok_s=round(tok_s, 1))

    primeira = tok_s
    descarregar(url, modelo, post=post)
    medir_tok_s(url, modelo, tokens=1, post=post)  # aquecimento: recarrega o modelo
    tok_s = medir_tok_s(url, modelo, post=post)
    if tok_s is not None and tok_s >= limite:
        return Medicao(
            True,
            f"GPU estava lenta ({primeira:.1f} tok/s); depois de recarregar o "
            f"modelo, {tok_s:.1f} tok/s.",
            tok_s=round(tok_s, 1),
            recarregou=True,
        )

    estado = pstate()
    medido = f"{tok_s:.1f}" if tok_s is not None else f"{primeira:.1f} (e depois não mediu)"
    return Medicao(
        False,
        f"GPU lenta: {medido} tok/s, abaixo do mínimo de {limite:g}, mesmo depois "
        "de recarregar o modelo"
        + (f" (estado de energia {estado})" if estado else "")
        + ". O job não começou. Feche o que estiver usando a GPU (jogo, editor "
        "de vídeo) ou reinicie o Ollama. Para rodar mesmo assim: NCX_ALARME_GPU=0.",
        tok_s=round(tok_s if tok_s is not None else primeira, 1),
        pstate=estado,
        recarregou=True,
    )
