"""Testes do dicionário de pronúncia (pronuncia.py) — puro texto, sem voz."""

from __future__ import annotations

import json

import pytest

import podcast
import pronuncia


@pytest.fixture
def dic():
    return pronuncia.Dicionario(
        siglas={"API": "a pê í", "SQL": "ésse quê éle", "UI": "u í"},
        termos={"commit": "cómit", "merge": "mêrdj", "pull request": "pul riquést",
                "app": "ép", "engine": "ên djin", "podcast": "pódquest"},
    )


def test_troca_sigla_e_termo(dic):
    assert pronuncia.aplicar("Fiz o commit na API.", dic) == "Fiz o cómit na a pê í."


def test_termo_ignora_caixa_e_sigla_nao(dic):
    assert pronuncia.aplicar("COMMIT e Merge", dic) == "cómit e mêrdj"
    # "api" minúsculo não é a sigla
    assert pronuncia.aplicar("a api", dic) == "a api"


def test_limite_de_palavra_nao_troca_palavra_comum(dic):
    """A ressalva do plano: sem limite de palavra, 'app' trocaria o meio de
    'apparel' e 'UI' o começo de 'UIs'/'Ruim'."""
    texto = "O apparel, as UIs, o aplicativo e o Ruim ficam iguais; o commits também."
    assert pronuncia.aplicar(texto, dic) == texto


def test_limite_de_palavra_vale_com_acento(dic):
    assert pronuncia.aplicar("appé e ápp", dic) == "appé e ápp"


def test_termo_de_duas_palavras_vence_o_mais_curto(dic):
    assert pronuncia.aplicar("Abri o pull request.", dic) == "Abri o pul riquést."


@pytest.mark.parametrize(
    "entrada,esperado",
    [
        ("saiu a v0.11.0", "saiu a versão zero ponto onze ponto zero"),
        ("a v2 chegou", "a versão dois chegou"),
        ("pacote 1.20.1 ok", "pacote um ponto vinte ponto um ok"),
        ("são 2.404 músicas", "são 2.404 músicas"),          # milhar, não versão
        ("1.000.000 de vezes", "1.000.000 de vezes"),        # milhar com 3 partes
        ("um copo de 1.5 litro", "um copo de 1.5 litro"),    # duas partes sem v
        ("fim da v1.2.", "fim da versão um ponto dois."),
    ],
)
def test_versoes_por_extenso(entrada, esperado):
    assert pronuncia.aplicar(entrada, pronuncia.Dicionario()) == esperado


def test_camelcase_e_snake_case_quebrados(dic):
    saida = pronuncia.aplicar("O gerar_podcast chama o OuroborosEngine.", dic)
    assert saida == "O gerar pódquest chama o Ouroboros ên djin."


def test_sigla_pura_nao_e_quebrada(dic):
    assert pronuncia.aplicar("HTML e JSON", pronuncia.Dicionario()) == "HTML e JSON"


@pytest.mark.parametrize(
    "n,esperado",
    [(0, "zero"), (16, "dezesseis"), (21, "vinte e um"), (100, "cem"), (101, "cento e um"),
     (345, "trezentos e quarenta e cinco"), (1000, "mil"), (1100, "mil e cem"),
     (2404, "dois mil quatrocentos e quatro"), (21000, "vinte e um mil")],
)
def test_numero_por_extenso(n, esperado, monkeypatch):
    # Garante a versão própria mesmo se o num2words estiver instalado.
    import builtins

    real = builtins.__import__

    def sem_num2words(nome, *a, **k):
        if nome == "num2words":
            raise ImportError
        return real(nome, *a, **k)

    monkeypatch.setattr(builtins, "__import__", sem_num2words)
    assert pronuncia.numero_por_extenso(n) == esperado


def test_termos_desconhecidos(dic):
    faltam = pronuncia.termos_desconhecidos(
        ["O commit do Karmabound usa DOM e shadowing.", "O gerar_podcast e o OuroborosEngine."], dic
    )
    assert "Karmabound" in faltam and "DOM" in faltam and "shadowing" in faltam
    assert "commit" not in faltam
    # Identificador: só os pedaços sem pronúncia contam (engine e podcast são conhecidos).
    assert "OuroborosEngine" not in faltam and "gerar_podcast" not in faltam
    # Palavra portuguesa comum não entra.
    assert "usa" not in faltam and "gerar" not in faltam


def test_termos_desconhecidos_sem_repetir(dic):
    assert pronuncia.termos_desconhecidos(["DOM DOM", "DOM"], dic) == ["DOM"]


def test_carregar_dicionario_do_json(tmp_path):
    arquivo = tmp_path / "p.json"
    arquivo.write_text(json.dumps({"siglas": {"GPU": "gê pê u"}, "termos": {"Deploy": "diplói"}}),
                       encoding="utf-8")
    dic = pronuncia.carregar_dicionario(arquivo)
    assert pronuncia.aplicar("deploy na GPU", dic) == "diplói na gê pê u"


def test_carregar_dicionario_ausente_e_vazio(tmp_path):
    dic = pronuncia.carregar_dicionario(tmp_path / "nao.json")
    assert pronuncia.aplicar("commit", dic) == "commit"


def test_json_do_projeto_e_valido():
    dados = json.loads(pronuncia.ARQUIVO_PADRAO.read_text(encoding="utf-8"))
    assert dados["siglas"] and dados["termos"]
    assert all(isinstance(v, str) and v for v in {**dados["siglas"], **dados["termos"]}.values())
    # Sigla é caixa alta (casa com caixa exata); termo pode ter qualquer caixa.
    assert all(any(c.isupper() for c in k) for k in dados["siglas"])


def test_cli_lista_os_termos(tmp_path, capsys):
    roteiro = tmp_path / "r.txt"
    roteiro.write_text("Rafa: O Zyxwk chegou.\n", encoding="utf-8")
    assert pronuncia.main([str(roteiro)]) == 0
    assert "Zyxwk" in capsys.readouterr().out


class _MotorQueGuarda(podcast.MotorTom):
    def __init__(self):
        super().__init__()
        self.textos = []

    def sintetizar(self, texto, apresentador, destino):
        self.textos.append(texto)
        return super().sintetizar(texto, apresentador, destino)


def test_estudio_aplica_a_pronuncia_so_no_audio(tmp_path, monkeypatch, dic):
    monkeypatch.setattr(podcast, "exportar_mp3", lambda *a, **k: None)
    motor = _MotorQueGuarda()
    res = podcast.gerar_podcast(
        "Rafa: Fiz o commit da v1.2.3.\nBruno: E o Zyxwk?", motor=motor,
        destino=tmp_path / "ep", dicionario=dic,
    )
    assert motor.textos[0] == "Fiz o cómit da versão um ponto dois ponto três."
    # O roteiro salvo guarda o texto original.
    salvo = json.loads((tmp_path / "ep" / "roteiro.json").read_text(encoding="utf-8"))
    assert "commit" in json.dumps(salvo, ensure_ascii=False)
    assert res["termos_sem_pronuncia"] == ["Zyxwk"]
