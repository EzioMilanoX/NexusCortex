"""Testes da rotina semanal: alarme de GPU (gpu.py), histórico de jobs em
SQLite (storage.py e as rotas da api), episódio no player (tags, capa e cópia
do podcast.py) e o relatório de etapas do recap. Sem Ollama, sem GPU, sem
FFmpeg obrigatório: as chamadas externas são falsas."""

from __future__ import annotations

import re
import shutil
import sqlite3
import struct
import subprocess
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import gpu
import podcast
import recap
import storage

LIGADO = {"NCX_ALARME_GPU": "1"}


# --------------------------------------------------------------------------
# gpu.py — alarme de GPU lenta
# --------------------------------------------------------------------------
class _OllamaFalso:
    """Responde ao /api/generate com a velocidade da vez (tok/s)."""

    def __init__(self, velocidades):
        self.velocidades = list(velocidades)
        self.chamadas: list[dict] = []

    def __call__(self, url, corpo, timeout):
        self.chamadas.append(corpo)
        if corpo.get("keep_alive") == 0:
            return {"done": True}
        if corpo["options"]["num_predict"] == 1:  # aquecimento
            return {"eval_count": 1, "eval_duration": 10**8}
        tok_s = self.velocidades.pop(0)
        if tok_s is None:
            raise OSError("conexão recusada")
        return {"eval_count": 20, "eval_duration": int(20 / tok_s * 1e9)}


def test_gpu_rapida_libera_o_job():
    ollama = _OllamaFalso([42.0])
    m = gpu.verificar_gpu("http://x", "m", post=ollama, pstate=lambda: "P2", ambiente=LIGADO)
    assert m.ok and m.tok_s == pytest.approx(42.0) and not m.recarregou
    assert len(ollama.chamadas) == 1
    assert ollama.chamadas[0]["options"]["num_predict"] == gpu.TOKENS_TESTE


def test_gpu_lenta_que_volta_depois_de_recarregar():
    ollama = _OllamaFalso([3.0, 40.0])
    m = gpu.verificar_gpu("http://x", "m", post=ollama, pstate=lambda: "P8", ambiente=LIGADO)
    assert m.ok and m.recarregou and m.tok_s == pytest.approx(40.0)
    assert {"model": "m", "keep_alive": 0} in ollama.chamadas  # descarregou


def test_gpu_lenta_mesmo_depois_de_recarregar_barra_o_job():
    ollama = _OllamaFalso([3.0, 4.0])
    m = gpu.verificar_gpu("http://x", "m", post=ollama, pstate=lambda: "P8", ambiente=LIGADO)
    assert not m.ok and m.recarregou
    assert "4.0 tok/s" in m.mensagem and "P8" in m.mensagem and "NCX_ALARME_GPU=0" in m.mensagem


def test_gpu_sem_medicao_nao_trava():
    m = gpu.verificar_gpu("http://x", "m", post=_OllamaFalso([None]), ambiente=LIGADO)
    assert m.ok and m.tok_s is None


def test_gpu_alarme_desligado_nem_chama_o_ollama():
    ollama = _OllamaFalso([])
    m = gpu.verificar_gpu("http://x", "m", post=ollama, ambiente={"NCX_ALARME_GPU": "0"})
    assert m.ok and ollama.chamadas == []


def test_gpu_limite_pelo_ambiente():
    assert gpu.limite_tok_s({"NCX_TOK_S_MIN": "25"}) == 25.0
    assert gpu.limite_tok_s({"NCX_TOK_S_MIN": "abc"}) == gpu.LIMITE_TOK_S
    ollama = _OllamaFalso([20.0, 20.0])
    m = gpu.verificar_gpu("http://x", "m", post=ollama, pstate=lambda: None,
                          ambiente={**LIGADO, "NCX_TOK_S_MIN": "25"})
    assert not m.ok


def test_gpu_resposta_sem_contagem_vira_none():
    assert gpu.medir_tok_s("http://x", "m", post=lambda *a: {"eval_count": 0}) is None


# --------------------------------------------------------------------------
# storage.py — histórico de jobs
# --------------------------------------------------------------------------
@pytest.fixture
def banco(tmp_path):
    b = storage.BancoJobs(tmp_path / "jobs.sqlite3")
    yield b
    b.fechar()


def test_banco_em_wal(banco):
    modo = sqlite3.connect(banco.caminho).execute("PRAGMA journal_mode").fetchone()[0]
    assert modo.lower() == "wal"


def test_banco_grava_etapas_e_duracao(banco):
    banco.novo_job("a", "agencia", "tema", "2026-12-15T10:00:00")
    banco.trocar_etapa("a", "medindo_gpu", quando="2026-12-15T10:00:05")
    banco.anotar("a", tok_s=41.5)
    banco.trocar_etapa("a", "executando", quando="2026-12-15T10:00:10")
    banco.trocar_etapa("a", "concluido", quando="2026-12-15T10:03:10", arquivo="out.md")
    job = banco.job("a")
    assert job["status"] == "concluido" and job["duracao_s"] == 190
    assert job["tok_s"] == 41.5 and job["arquivo"] == "out.md"
    assert [e["nome"] for e in job["etapas"]] == ["na_fila", "medindo_gpu", "executando"]
    assert [e["duracao_s"] for e in job["etapas"]] == [5, 5, 180]


def test_banco_job_aberto_vira_interrompido_ao_reabrir(tmp_path):
    caminho = tmp_path / "j.sqlite3"
    b = storage.BancoJobs(caminho)
    b.novo_job("x", "podcast", "t", "2026-12-15T10:00:00")
    b.trocar_etapa("x", "sintetizando", quando="2026-12-15T10:01:00")
    b.novo_job("y", "agencia", "t", "2026-12-15T10:00:00")
    b.trocar_etapa("y", "concluido", quando="2026-12-15T10:02:00")
    b.fechar()

    reaberto = storage.BancoJobs(caminho)  # "a API reiniciou"
    assert reaberto.interrompidos == 1
    x = reaberto.job("x")
    assert x["status"] == "interrompido" and x["terminado_em"]
    assert all(e["fim"] for e in x["etapas"])
    assert reaberto.job("y")["status"] == "concluido"
    reaberto.fechar()


def test_banco_estatisticas_por_tipo(banco):
    for i, minutos in enumerate((2, 4)):
        banco.novo_job(f"j{i}", "agencia", "t", "2026-12-15T10:00:00")
        banco.anotar(f"j{i}", tok_s=40.0 + i * 2)
        banco.trocar_etapa(f"j{i}", "concluido", quando=f"2026-12-15T10:0{minutos}:00")
    banco.novo_job("e", "agencia", "t", "2026-12-15T10:00:00")
    banco.trocar_etapa("e", "erro", quando="2026-12-15T10:09:00", detalhe="pifou")
    est = banco.estatisticas()
    assert est == [{"tipo": "agencia", "jobs": 2, "media_s": 180.0, "min_s": 120.0,
                    "max_s": 240.0, "tok_s_medio": 41.0}]
    assert banco.job("e")["detalhe"] == "pifou"
    assert [j["job_id"] for j in banco.historico(2)] == ["e", "j1"]


def test_banco_caminho_pelo_ambiente(monkeypatch, tmp_path):
    monkeypatch.setenv("NCX_BANCO_JOBS", str(tmp_path / "outro.db"))
    assert storage.caminho_padrao() == tmp_path / "outro.db"


@pytest.fixture
def api_com_banco(tmp_path, monkeypatch):
    import api

    b = storage.BancoJobs(tmp_path / "api.sqlite3")
    monkeypatch.setattr(api, "_banco_jobs", b)
    monkeypatch.setattr(api, "diagnostico_ollama", lambda: None)
    yield api, b
    b.fechar()


def test_api_grava_o_job_no_banco_e_o_status_sobrevive(api_com_banco, monkeypatch):
    from fastapi.testclient import TestClient

    api, banco = api_com_banco
    monkeypatch.setattr(
        api, "_gerar_resultado",
        lambda *a, **k: {"conteudo": "x", "conteudo_limpo": "x", "arquivo": "output/x.md",
                         "tipo": "analise", "linguagem": ""},
    )
    cliente = TestClient(api.app)
    job_id = cliente.post("/agencia", json={"tema": "teste"}).json()["job_id"]

    gravado = banco.job(job_id)
    assert gravado["status"] == "concluido" and gravado["tipo"] == "agencia"
    assert gravado["arquivo"] == "output/x.md"
    assert [e["nome"] for e in gravado["etapas"]] == ["na_fila", "medindo_gpu", "executando"]

    # "Reinício": o job some da memória, mas o /status acha no histórico.
    monkeypatch.setattr(api, "_jobs", {})
    r = cliente.get(f"/status/{job_id}")
    assert r.status_code == 200 and r.json()["do_historico"] is True

    hist = cliente.get("/jobs/historico").json()
    assert hist["jobs"][0]["job_id"] == job_id
    assert hist["estatisticas"][0]["tipo"] == "agencia"
    assert cliente.get("/jobs/historico?limite=0").status_code == 400


def test_api_gpu_lenta_falha_o_job_com_a_explicacao(api_com_banco, monkeypatch):
    from fastapi.testclient import TestClient

    api, banco = api_com_banco
    monkeypatch.setattr(
        api.gpu, "verificar_gpu",
        lambda *a, **k: gpu.Medicao(False, "GPU lenta: 3.0 tok/s", tok_s=3.0, pstate="P8"),
    )
    chamou = []
    monkeypatch.setattr(api, "_gerar_resultado", lambda *a, **k: chamou.append(1))
    cliente = TestClient(api.app)
    job_id = cliente.post("/agencia", json={"tema": "teste"}).json()["job_id"]

    job = cliente.get(f"/status/{job_id}").json()
    assert job["status"] == "erro" and "GPU lenta" in job["detalhe"]
    assert chamou == []  # a equipe nem começou
    assert banco.job(job_id)["tok_s"] == 3.0


# --------------------------------------------------------------------------
# podcast.py — tags, capa e cópia para o player
# --------------------------------------------------------------------------
def test_tags_poem_a_data_no_titulo():
    quando = datetime(2026, 12, 13, 9, 0)
    tags = podcast.tags_do_episodio("Revisão semanal", "Revisão semanal", quando)
    assert tags["title"] == "Revisão semanal 2026-12-13"
    assert tags["album"] == "Revisão semanal" and tags["genre"] == "Podcast"
    assert tags["date"] == "2026-12-13"
    assert podcast.tags_do_episodio(None, None, quando)["album"] == podcast.ALBUM_PADRAO


def test_comando_mp3_com_tags_e_capa(tmp_path):
    argv = podcast.comando_mp3(
        "ffmpeg", tmp_path / "p.wav", tmp_path / "p.mp3",
        tags={"title": "Ep 2026-12-13", "album": "Revisão semanal", "vazio": ""},
        capa=tmp_path / "capa.png",
    )
    assert argv[argv.index("-id3v2_version") + 1] == "3"
    assert "title=Ep 2026-12-13" in argv and "album=Revisão semanal" in argv
    assert not any(a.startswith("vazio=") for a in argv)
    assert ["-map", "0:a", "-map", "1:v"] == argv[argv.index("-map") : argv.index("-map") + 4]
    assert argv[-1].endswith("p.mp3")


def test_comando_mp3_sem_tags_e_o_de_antes(tmp_path):
    argv = podcast.comando_mp3("ffmpeg", tmp_path / "p.wav", tmp_path / "p.mp3")
    assert "-id3v2_version" not in argv and "-map" not in argv


def test_comando_mp3_normaliza_o_volume_e_mantem_a_taxa(tmp_path):
    argv = podcast.comando_mp3("ffmpeg", tmp_path / "p.wav", tmp_path / "p.mp3", taxa=22050)
    assert argv[argv.index("-af") + 1] == "loudnorm=I=-16:TP=-1.5:LRA=11"
    assert argv[argv.index("-ar") + 1] == "22050"
    assert argv.index("-af") < argv.index("-codec:a")  # filtro antes do encoder
    sem = podcast.comando_mp3("ffmpeg", tmp_path / "p.wav", tmp_path / "p.mp3", loudnorm=None)
    assert "-af" not in sem and "-ar" not in sem


def test_exportar_mp3_passa_a_taxa_do_wav(tmp_path, monkeypatch):
    wav = podcast.escrever_wav(tmp_path / "p.wav", podcast.silencio(0.1), taxa=16000)
    recebido = {}

    def run_falso(argv, **kwargs):
        recebido["argv"] = argv
        Path(argv[-1]).write_bytes(b"mp3")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(podcast.shutil, "which", lambda nome: "ffmpeg")
    monkeypatch.setattr(podcast.subprocess, "run", run_falso)
    assert podcast.exportar_mp3(wav) == tmp_path / "p.mp3"
    argv = recebido["argv"]
    assert "-af" in argv and argv[argv.index("-ar") + 1] == "16000"


def test_exportar_mp3_sem_o_filtro_se_o_encode_falhar(tmp_path, monkeypatch):
    wav = podcast.escrever_wav(tmp_path / "p.wav", podcast.silencio(0.1))
    tentativas = []

    def run_falso(argv, **kwargs):
        tentativas.append("-af" in argv)
        if "-af" in argv:
            return subprocess.CompletedProcess(argv, 3, "", "lame abortou")
        Path(argv[-1]).write_bytes(b"mp3")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(podcast.shutil, "which", lambda nome: "ffmpeg")
    monkeypatch.setattr(podcast.subprocess, "run", run_falso)
    assert podcast.exportar_mp3(wav) == tmp_path / "p.mp3"
    assert tentativas == [True, False]


def test_capa_e_um_png_valido(tmp_path):
    caminho = podcast.gerar_capa(tmp_path / "capa.png", "Revisão semanal", lado=64)
    dados = caminho.read_bytes()
    assert dados[:8] == b"\x89PNG\r\n\x1a\n"
    largura, altura = struct.unpack(">II", dados[16:24])
    assert (largura, altura) == (64, 64)
    # CRC do IHDR confere (PNG que o player consegue abrir)
    assert struct.unpack(">I", dados[29:33])[0] == zlib.crc32(dados[12:29]) & 0xFFFFFFFF
    outra = podcast.gerar_capa(tmp_path / "outra.png", "Outro título", lado=64).read_bytes()
    assert outra != dados  # a semente muda a onda


def test_enviar_para_player_copia_para_a_pasta_do_album(tmp_path):
    mp3 = tmp_path / "programa.mp3"
    mp3.write_bytes(b"ID3fake")
    player = tmp_path / "Music"
    player.mkdir()
    destino = podcast.enviar_para_player(mp3, player, album="Revisão semanal",
                                         titulo="Revisão semanal 2026-12-13")
    assert destino == player / "Revisão semanal" / "Revisão semanal 2026-12-13.mp3"
    assert destino.read_bytes() == b"ID3fake"
    # De novo no mesmo dia: sobrescreve, não duplica.
    podcast.enviar_para_player(mp3, player, album="Revisão semanal", titulo="Revisão semanal 2026-12-13")
    assert len(list((player / "Revisão semanal").iterdir())) == 1


def test_enviar_para_player_recusa_pasta_inexistente(tmp_path):
    with pytest.raises(podcast.ErroPodcast, match="NCX_PASTA_PLAYER"):
        podcast.enviar_para_player(tmp_path / "x.mp3", tmp_path / "nao", album="a", titulo="t")


def test_nome_de_arquivo_tira_caracteres_proibidos():
    assert podcast._nome_de_arquivo('a/b:c*?"<>|d') == "abcd"


def test_gerar_podcast_manda_tags_e_capa_e_copia(tmp_path, monkeypatch):
    recebido = {}

    def mp3_falso(wav, destino=None, **k):
        recebido.update(k)
        saida = Path(wav).with_suffix(".mp3")
        saida.write_bytes(b"mp3")
        return saida

    monkeypatch.setattr(podcast, "exportar_mp3", mp3_falso)
    player = tmp_path / "Music"
    player.mkdir()
    res = podcast.gerar_podcast(
        "Rafa: oi.\nBruno: tchau.", titulo="Revisão semanal", motor="tom",
        destino=tmp_path / "ep", album="Revisão semanal", pasta_player=player,
    )
    assert recebido["tags"]["album"] == "Revisão semanal"
    assert Path(recebido["capa"]).is_file()
    assert Path(res["arquivo_no_player"]).parent == player / "Revisão semanal"
    assert res["aviso_player"] is None


def test_gerar_podcast_sem_ffmpeg_avisa_e_nao_copia(tmp_path, monkeypatch):
    monkeypatch.setattr(podcast, "exportar_mp3", lambda *a, **k: None)
    res = podcast.gerar_podcast("Rafa: oi.", motor="tom", destino=tmp_path / "ep",
                                pasta_player=tmp_path)
    assert res["arquivo_no_player"] is None and "FFmpeg" in res["aviso_player"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg não instalado")
def test_mp3_real_tem_tags_e_capa(tmp_path):
    """Integração leve: só roda onde o FFmpeg existe. Lê o ID3 do arquivo."""
    wav = podcast.escrever_wav(tmp_path / "p.wav", podcast.silencio(0.5))
    capa = podcast.gerar_capa(tmp_path / "capa.png", "x", lado=32)
    mp3 = podcast.exportar_mp3(wav, tags={"title": "Ep teste", "album": "Revisão semanal"}, capa=capa)
    assert mp3 is not None
    dados = mp3.read_bytes()
    assert dados[:3] == b"ID3" and dados[3] == 3  # ID3v2.3
    assert b"APIC" in dados and b"TALB" in dados


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg não instalado")
def test_mp3_real_sai_perto_de_16_lufs(tmp_path):
    """Integração leve: um tom baixo (~-30 LUFS) sai perto de -16 LUFS no MP3."""
    taxa = podcast.TAXA_PADRAO
    t = np.arange(taxa * 4, dtype=np.float32) / taxa
    wav = podcast.escrever_wav(tmp_path / "baixo.wav", 0.03 * np.sin(2 * np.pi * 440 * t), taxa=taxa)
    mp3 = podcast.exportar_mp3(wav)
    assert mp3 is not None
    medida = subprocess.run(
        [shutil.which("ffmpeg"), "-hide_banner", "-nostats", "-i", str(mp3),
         "-af", "ebur128", "-f", "null", "-"],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60,
    ).stderr
    integrado = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", medida)[-1])
    assert -18.0 <= integrado <= -14.0


def test_cli_player_sem_pasta_da_erro(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("NCX_PASTA_PLAYER", raising=False)
    roteiro = tmp_path / "r.txt"
    roteiro.write_text("Rafa: oi.", encoding="utf-8")
    assert podcast.main([str(roteiro), "--player"]) == 1
    assert "NCX_PASTA_PLAYER" in capsys.readouterr().out


def test_api_podcast_player_exige_a_pasta_do_servidor(monkeypatch):
    from fastapi.testclient import TestClient

    import api

    monkeypatch.delenv("NCX_PASTA_PLAYER", raising=False)
    r = TestClient(api.app).post(
        "/podcast", json={"roteiro": "Rafa: oi.", "motor": "tom", "enviar_ao_player": True}
    )
    assert r.status_code == 400 and "NCX_PASTA_PLAYER" in r.json()["detail"]


# --------------------------------------------------------------------------
# recap.py — tempo e saída de cada etapa
# --------------------------------------------------------------------------
class _Tarefa:
    def __init__(self, raw):
        self.raw = raw


class _SaidaComTarefas:
    def __init__(self, partes):
        self.tasks_output = [_Tarefa(p) for p in partes]
        self.raw = partes[-1]


class _EquipeComCallback:
    def __init__(self, partes):
        self.partes = partes
        self.task_callback = None

    def kickoff(self):
        for p in self.partes:
            if self.task_callback:
                self.task_callback(_Tarefa(p))
        return _SaidaComTarefas(self.partes)


def test_recap_mede_cada_etapa_e_grava_o_relatorio(tmp_path, monkeypatch):
    from tests.test_especialistas import GIT_PADRAO, _git_falso, _montar_raiz

    raiz = _montar_raiz(tmp_path)
    git = _git_falso(GIT_PADRAO)
    partes = ["# Revisão (Revisor) com progresso inventado", "# Revisão (Crítico) corrigida"]
    monkeypatch.setattr(recap, "montar_equipe_recap", lambda *a, **k: _EquipeComCallback(partes))
    res = recap.gerar_recap(7, raiz=raiz, llm=object(), git=git, pasta_saida=tmp_path / "s")

    assert list(res["tempos"]) == ["coleta", "Revisor", "Crítico"]
    etapas = Path(res["arquivo_etapas"]).read_text(encoding="utf-8")
    assert "## Saída do Revisor" in etapas and "progresso inventado" in etapas
    assert "## Saída do Crítico" in etapas and "Dados da semana" in etapas


def test_relatorio_de_etapas_vazio_sem_saidas():
    assert recap.relatorio_de_etapas(object(), ["Revisor"], {"coleta": 0.1}, "r") == ""
