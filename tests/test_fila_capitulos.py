"""Fila de um job por vez (fila.py, api, recap pela API) e capítulos por bloco
(podcast.notas.md, blocos da pauta, um capítulo por projeto no recap).

Tudo hermético: crew e LLM falsos, motor 'tom', sem FFmpeg, sem Ollama, sem rede."""

from __future__ import annotations

import threading
import urllib.error
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api
import fila
import podcast
import recap
from podcast import Fala

PAUTA_COM_FONTES = (
    "1. Abertura | o que e o tema (https://exemplo.org/tema)\n"
    "2. Exemplos | dilema do prisioneiro, leilao (https://exemplo.org/dilema).\n"
    "3. Fecho | onde isso aparece no dia a dia\n"
)


# ---------------------------------------------------------------------------
# fila.FilaSerial
# ---------------------------------------------------------------------------
def test_fila_roda_um_por_vez_na_ordem_e_mostra_a_posicao():
    f = fila.FilaSerial()
    ordem: list[str] = []
    rodando = [0]
    maximo = [0]
    liberar_a = threading.Event()
    a_comecou = threading.Event()

    def trabalho(nome: str, esperar: threading.Event | None = None):
        rodando[0] += 1
        maximo[0] = max(maximo[0], rodando[0])
        if esperar is not None:
            a_comecou.set()
            assert esperar.wait(5)
        ordem.append(nome)
        rodando[0] -= 1

    f.enfileirar("A", trabalho, "A", liberar_a)
    consumidor = threading.Thread(target=f.drenar)
    consumidor.start()
    assert a_comecou.wait(5)

    assert f.enfileirar("B", trabalho, "B") == 1
    assert f.enfileirar("C", trabalho, "C") == 2
    f.drenar()  # outro consumidor já está ativo: volta na hora, sem rodar nada
    assert ordem == []
    assert f.posicao("B") == 1 and f.posicao("C") == 2 and f.posicao("A") is None
    assert f.na_frente("C") == 2  # B esperando + A rodando
    assert f.estado() == {"rodando": "A", "esperando": ["B", "C"]}

    liberar_a.set()
    consumidor.join(5)
    assert ordem == ["A", "B", "C"] and maximo[0] == 1
    assert f.estado() == {"rodando": None, "esperando": []}


def test_fila_segue_depois_de_um_job_que_explode(capsys):
    f = fila.FilaSerial()
    feitos: list[str] = []

    def explode():
        raise RuntimeError("bug no job")

    f.enfileirar("A", explode)
    f.enfileirar("B", feitos.append, "B")
    f.drenar()
    assert feitos == ["B"] and "bug no job" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# api: posição na fila no /status e GET /fila
# ---------------------------------------------------------------------------
@pytest.fixture
def cliente(monkeypatch):
    monkeypatch.setattr(api, "diagnostico_ollama", lambda: None)
    monkeypatch.setattr(
        api, "_gerar_resultado",
        lambda *a, **k: {"conteudo": "x", "conteudo_limpo": "x", "arquivo": "output/x.md",
                         "tipo": "analise", "linguagem": ""},
    )
    return TestClient(api.app)


def test_status_mostra_a_posicao_enquanto_espera(cliente, monkeypatch):
    parada = fila.FilaSerial()
    monkeypatch.setattr(parada, "drenar", lambda: None)  # ninguém consome: ficam esperando
    monkeypatch.setattr(api, "_fila", parada)

    j1 = cliente.post("/agencia", json={"tema": "um"}).json()["job_id"]
    j2 = cliente.post("/agencia", json={"tema": "dois"}).json()["job_id"]
    s2 = cliente.get(f"/status/{j2}").json()
    assert s2["status"] == "na_fila" and s2["posicao_fila"] == 2 and s2["na_frente"] == 1
    assert cliente.get("/fila").json() == {"rodando": None, "esperando": [j1, j2]}

    fila.FilaSerial.drenar(parada)  # agora consome, na ordem
    for j in (j1, j2):
        job = cliente.get(f"/status/{j}").json()
        assert job["status"] == "concluido" and "posicao_fila" not in job


def test_todos_os_jobs_passam_pela_fila(cliente, monkeypatch):
    vistos: list[str] = []
    original = api._fila.enfileirar
    monkeypatch.setattr(
        api._fila, "enfileirar", lambda job_id, *a: vistos.append(job_id) or original(job_id, *a)
    )
    # Crítico falso: o job não pode chamar o Ollama de verdade
    monkeypatch.setattr(api.critica, "gerar_critica",
                        lambda *a, **k: {"conteudo": "ok", "arquivo": "output/critica/x.md"})
    r = cliente.post("/agencia", json={"tema": "x"})
    assert r.json()["job_id"] in vistos
    r = cliente.post("/critica", json={"texto": "Um texto curto para revisar."})
    assert r.json()["job_id"] in vistos
    assert cliente.get(f"/status/{r.json()['job_id']}").json()["status"] == "concluido"


# ---------------------------------------------------------------------------
# recap: entra na fila da API quando ela está no ar
# ---------------------------------------------------------------------------
def test_api_no_ar():
    def fora(*a, **k):
        raise urllib.error.URLError("recusado")

    assert recap.api_no_ar("http://x", http=fora) is False
    assert recap.api_no_ar("http://x", http=lambda *a: {"rodando": None}) is True


def _http_falso(estados: list[dict], pedidos: list):
    def http(url, corpo=None, timeout=10):
        pedidos.append((url, corpo))
        if corpo is not None:
            return {"job_id": "abc123456789"}
        return estados.pop(0)
    return http


def test_recap_pela_api_acompanha_ate_concluir():
    pedidos: list = []
    avisos: list[str] = []
    http = _http_falso([
        {"status": "na_fila", "na_frente": 2},
        {"status": "na_fila", "na_frente": 2},
        {"status": "executando"},
        {"status": "concluido", "arquivo_salvo": "output/recap/r.txt"},
    ], pedidos)
    job = recap.recap_pela_api("http://api", 7, "roteiro", 5, http=http,
                               dormir=lambda s: None, avisar=avisos.append)
    assert job["arquivo_salvo"] == "output/recap/r.txt"
    assert pedidos[0] == ("http://api/recap", {"dias": 7, "formato": "roteiro", "minutos": 5})
    assert "[Recap] na fila, 2 job(s) na frente" in avisos
    assert avisos.count("[Recap] na fila, 2 job(s) na frente") == 1  # só avisa quando muda


def test_recap_pela_api_erro_e_espera_longa():
    http = _http_falso([{"status": "erro", "detalhe": "GPU lenta"}], [])
    with pytest.raises(recap.ErroRecap, match="GPU lenta"):
        recap.recap_pela_api("http://api", 7, "relatorio", 5, http=http,
                             dormir=lambda s: None, avisar=lambda m: None)

    relogio = iter([0, recap.ESPERA_MAX_S + 1])
    http = _http_falso([], [])
    with pytest.raises(recap.ErroRecap, match="sem concluir"):
        recap.recap_pela_api("http://api", 7, "relatorio", 5, http=http,
                             dormir=lambda s: None, relogio=lambda: next(relogio),
                             avisar=lambda m: None)


def test_cli_usa_a_api_quando_ela_esta_no_ar(monkeypatch, capsys):
    monkeypatch.setattr(recap, "api_no_ar", lambda base: True)
    monkeypatch.setattr(recap, "recap_pela_api",
                        lambda *a, **k: {"arquivo_salvo": "output/recap/r.txt", "tempos": {}})
    monkeypatch.setattr(recap, "gerar_recap", lambda *a, **k: pytest.fail("rodou local"))
    assert recap.main_cli(["--roteiro"]) == 0
    assert "output/recap/r.txt" in capsys.readouterr().out


def test_cli_local_e_raiz_nao_passam_pela_api(monkeypatch, tmp_path):
    monkeypatch.setattr(recap, "api_no_ar", lambda base: pytest.fail("consultou a API"))
    monkeypatch.setattr(recap.main, "diagnostico_ollama", lambda: "Ollama fora")
    assert recap.main_cli(["--local"]) == 1
    assert recap.main_cli(["--raiz", str(tmp_path)]) == 1


# ---------------------------------------------------------------------------
# Capítulos: roteiro marcado, notas.md, blocos da pauta
# ---------------------------------------------------------------------------
def test_parse_marca_o_capitulo_sem_mudar_a_fala():
    falas = podcast.parse_roteiro(
        "# Roteiro\n## Abre\nAna: Bom dia a todos.\n### detalhe\nBruno: Bom dia.\n"
        "## Fecho\nAna: Até a próxima."
    )
    assert [f.capitulo for f in falas] == ["Abre", "Abre", "Fecho"]
    assert falas[0] == Fala("Ana", "Bom dia a todos.")  # capítulo fora da igualdade
    # O roteiro normalizado (o que volta ao editor) preserva os capítulos
    de_novo = podcast.parse_roteiro(podcast.roteiro_normalizado(falas))
    assert [(f.texto, f.capitulo) for f in de_novo] == [(f.texto, f.capitulo) for f in falas]


def test_titulo_do_bloco_e_fontes():
    assert podcast.titulo_do_bloco("O que é e de onde veio | definição exata") == "O que é e de onde veio"
    assert podcast.titulo_do_bloco("palavra " * 20).endswith("…")
    assert podcast.extrair_fontes(PAUTA_COM_FONTES + " https://exemplo.org/tema") == [
        "https://exemplo.org/tema", "https://exemplo.org/dilema"]


def test_capitulos_com_abertura_e_sem_marca():
    falas = [Fala("A", "x"), Fala("B", "y", "Meio"), Fala("A", "z", "Meio"), Fala("B", "w", "Fim")]
    assert podcast.capitulos(falas, [0.0, 3.0, 5.5, 9.25]) == [
        {"titulo": "Abertura", "inicio": 0.0},
        {"titulo": "Meio", "inicio": 3.0},
        {"titulo": "Fim", "inicio": 9.25},
    ]
    assert podcast.capitulos([Fala("A", "x")], [0.0]) == []


def test_montar_programa_devolve_o_inicio_de_cada_fala(tmp_path):
    taxa = 1000
    segs = []
    for i, dur in enumerate((1.0, 2.0, 0.5)):
        segs.append(podcast.escrever_wav(tmp_path / f"{i}.wav", podcast.silencio(dur, taxa) + 0.1, taxa))
    prog = podcast.montar_programa(segs, tmp_path / "p.wav", locutores=["A", "A", "B"], taxa=taxa,
                                   pausa=0.25, pausa_troca=0.5, equalizar_vozes=False)
    assert prog["inicios"] == [0.0, 1.25, 3.75]
    trilha = podcast.escrever_wav(tmp_path / "t.wav", podcast.silencio(1.0, taxa) + 0.05, taxa)
    com = podcast.montar_programa(segs, tmp_path / "q.wav", locutores=["A", "A", "B"], taxa=taxa,
                                  pausa=0.25, pausa_troca=0.5, equalizar_vozes=False,
                                  trilha=trilha, intro=2.0)
    assert com["inicios"] == [2.0, 3.25, 5.75]  # a fala entra depois da introdução


def test_gerar_podcast_escreve_o_notas_md(tmp_path, monkeypatch):
    monkeypatch.setattr(podcast, "exportar_mp3", lambda *a, **k: None)
    roteiro = ("## Abertura do tema\nAna: Bom dia, hoje falamos de jogos.\n"
               "Bruno: E de dilemas.\n## Exemplos\nAna: O dilema do prisioneiro é o clássico.")
    res = podcast.gerar_podcast(roteiro, titulo="Teste", motor="tom", destino=tmp_path / "ep",
                                fontes=["https://exemplo.org/tema"])
    notas = Path(res["arquivo_notas"]).read_text(encoding="utf-8")
    assert [c["titulo"] for c in res["capitulos"]] == ["Abertura do tema", "Exemplos"]
    assert res["capitulos"][0]["inicio"] == 0.0 and res["capitulos"][1]["inicio"] > 0
    assert "- 00:00 — Abertura do tema" in notas and "## Fontes" in notas
    assert "https://exemplo.org/tema" in notas
    # Sem marcas: notas.md só com a duração
    sem = podcast.gerar_podcast("Ana: Uma fala só, sem capítulo.", motor="tom",
                                destino=tmp_path / "ep2")
    assert sem["capitulos"] == [] and "## Blocos" not in Path(sem["arquivo_notas"]).read_text(
        encoding="utf-8")


@pytest.fixture
def estudio_com_fontes(cliente, tmp_path, monkeypatch):
    from tests.test_api import _LLMFalso

    monkeypatch.setattr(api.estudio, "PODCAST_DIR", tmp_path / "podcast")
    monkeypatch.setattr(api.estudio, "exportar_mp3", lambda *a, **k: None)
    monkeypatch.setattr(api, "criar_llm", lambda: _LLMFalso())
    monkeypatch.setattr(
        api, "_gerar_resultado",
        lambda *a, **k: {"conteudo": "", "conteudo_limpo": PAUTA_COM_FONTES,
                         "arquivo": "output/pauta.txt", "tipo": "analise", "linguagem": ""},
    )
    return cliente


def test_roteiro_em_blocos_volta_com_capitulos_e_fontes(estudio_com_fontes):
    c = estudio_com_fontes
    r = c.post("/podcast/roteiro", json={"tema": "teoria dos jogos", "minutos": 5})
    job = c.get(f"/status/{r.json()['job_id']}").json()
    assert job["status"] == "concluido", job.get("detalhe")
    titulos = [linha for linha in job["roteiro"].splitlines() if linha.startswith("## ")]
    assert titulos == ["## Abertura", "## Exemplos", "## Fecho"]
    assert job["fontes"] == ["https://exemplo.org/tema", "https://exemplo.org/dilema"]

    # O estúdio reenvia o roteiro editado + as fontes: o episódio sai com o notas.md
    r = c.post("/podcast", json={"roteiro": job["roteiro"], "fontes": job["fontes"], "motor": "tom"})
    ep = c.get(f"/status/{r.json()['job_id']}").json()
    assert ep["status"] == "concluido", ep.get("detalhe")
    assert [cap["titulo"] for cap in ep["capitulos"]] == ["Abertura", "Exemplos", "Fecho"]
    assert "https://exemplo.org/dilema" in Path(ep["arquivo_notas"]).read_text(encoding="utf-8")


def test_podcast_por_tema_leva_as_fontes_da_pauta(estudio_com_fontes):
    c = estudio_com_fontes
    r = c.post("/podcast", json={"tema": "teoria dos jogos", "minutos": 5, "motor": "tom"})
    ep = c.get(f"/status/{r.json()['job_id']}").json()
    assert ep["status"] == "concluido", ep.get("detalhe")
    assert len(ep["capitulos"]) == 3
    assert "https://exemplo.org/tema" in Path(ep["arquivo_notas"]).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Recap: um capítulo por projeto
# ---------------------------------------------------------------------------
def test_capitulos_por_projeto():
    falas = [
        Fala("Rafa", "Bom dia, revisão da semana!"),
        Fala("Bruno", "O NCX ganhou uma fila de jobs."),
        Fala("Rafa", "E segue firme."),
        Fala("Bruno", "Já o Sistema de Estudos Automatizado agrupou as repetidas."),
        Fala("Rafa", "Voltando ao NexusCortex: falta testar."),
    ]
    nomes = ["NexusCortex(NCX)", "Sistema de Estudos Automatizado(S.E.A.)", "Parado"]
    caps = [f.capitulo for f in recap.capitulos_por_projeto(falas, nomes)]
    assert caps == ["Abertura", "NexusCortex", "NexusCortex",
                    "Sistema de Estudos Automatizado", "Sistema de Estudos Automatizado"]
    # Nenhum projeto citado: sem capítulos (nada de um "Abertura" solitário)
    assert all(not f.capitulo for f in recap.capitulos_por_projeto(falas[:1], nomes))
