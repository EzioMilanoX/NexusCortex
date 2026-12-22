"""Testes das conferências por código depois do Revisor: citação com ID curto
(citacoes.py + busca_web) e código gerado testado (conferir_codigo.py +
main.conferir_entrega). Sem rede, sem Ollama: o embedder e o LLM são falsos."""

from __future__ import annotations

import pytest

import citacoes
import conferir_codigo
import main


# --------------------------------------------------------------------------
# Registro de fontes
# --------------------------------------------------------------------------
def test_registro_da_ids_curtos_e_reusa_a_mesma_url():
    reg = citacoes.RegistroFontes()
    assert reg.registrar("https://a", "resumo") == "S1"
    assert reg.registrar("https://b", "outro") == "S2"
    assert reg.registrar("https://a", "texto bem mais longo da página") == "S1"
    assert reg.todas()["S1"].trecho == "texto bem mais longo da página"


def test_registro_fontes_desde_o_marco_inclui_url_reusada():
    reg = citacoes.RegistroFontes()
    reg.registrar("https://velha", "x")
    marco = reg.marco()
    reg.registrar("https://nova", "y")
    assert set(reg.fontes_desde(marco)) == {"S2"}
    reg.registrar("https://velha", "x")  # o job atual leu de novo
    assert set(reg.fontes_desde(marco)) == {"S1", "S2"}


def test_registro_respeita_o_teto():
    reg = citacoes.RegistroFontes(maximo=2)
    for i in range(4):
        reg.registrar(f"https://{i}", "t")
    assert set(reg.todas()) == {"S3", "S4"}


# --------------------------------------------------------------------------
# Conferência dos IDs
# --------------------------------------------------------------------------
def _fontes(*urls):
    return {f"S{i}": citacoes.Fonte(f"S{i}", u, f"trecho {i}", i) for i, u in enumerate(urls, 1)}


def test_conferir_marca_id_inexistente_e_lista_as_fontes():
    texto = "Nash formulou em 1950 [S1]. O jogo é antigo [S1, S7]. Outro fato [S2]."
    conf = citacoes.conferir(texto, _fontes("https://wiki", "https://blog"))
    assert conf.citadas == ["S1", "S2", "S7"] and conf.inexistentes == ["S7"]
    assert "[S1, S7 — fonte inexistente]" in conf.texto
    assert "Nash formulou em 1950 [S1]." in conf.texto  # nada apagado
    assert conf.texto.rstrip().endswith("- [S2] https://blog")
    assert "## Fontes" in conf.texto and "- [S1] https://wiki" in conf.texto


def test_conferir_sem_citacao_nao_mexe_no_texto():
    texto = "Relatório sem fonte nenhuma. Nota [1] da Wikipédia."
    conf = citacoes.conferir(texto, _fontes("https://a"))
    assert conf.texto == texto and conf.citadas == []


def test_conferir_so_ids_inventados_nao_cria_secao_de_fontes():
    conf = citacoes.conferir("Fato [S3].", {})
    assert "## Fontes" not in conf.texto and conf.inexistentes == ["S3"]


def _embed_por_palavra(textos):
    """Embedder falso: vetor de presença de três palavras-chave."""
    chaves = ("nash", "solar", "jogo")
    return [[1.0 if c in t.lower() else 0.0 for c in chaves] + [0.01] for t in textos]


def test_conferir_lastro_marca_frase_que_nao_se_parece_com_o_trecho():
    fontes = {
        "S1": citacoes.Fonte("S1", "https://wiki", "O equilíbrio de Nash num jogo.", 1),
        "S2": citacoes.Fonte("S2", "https://solar", "Energia solar fotovoltaica.", 2),
    }
    texto = "O equilíbrio de Nash vale no jogo [S1]. A energia solar é Nash [S2]. Painel bom [S2]."
    conf = citacoes.conferir(texto, fontes, embed=_embed_por_palavra, limiar=0.6)
    assert conf.lastro_conferido
    assert "Painel bom [S2]. [sem lastro em S2]" in conf.texto
    assert "jogo [S1]. [sem lastro" not in conf.texto
    assert conf.sem_lastro == ["Painel bom ."]


def test_conferir_lastro_sem_embedder_disponivel_segue_so_com_ids():
    def quebra(_):
        raise OSError("Ollama fora")

    conf = citacoes.conferir("Fato [S1].", _fontes("https://a"), embed=quebra)
    assert not conf.lastro_conferido and "sem lastro" not in conf.texto


def test_lastro_desligado_por_padrao():
    assert not citacoes.lastro_ligado({})
    assert citacoes.lastro_ligado({"NCX_CONFERIR_LASTRO": "1"})


def test_cosseno():
    assert citacoes.cosseno([1, 0], [1, 0]) == pytest.approx(1.0)
    assert citacoes.cosseno([1, 0], [0, 1]) == pytest.approx(0.0)
    assert citacoes.cosseno([0, 0], [1, 1]) == 0.0


# --------------------------------------------------------------------------
# busca_web e ler_pagina_web entregam o ID
# --------------------------------------------------------------------------
def test_busca_web_numera_os_resultados(monkeypatch):
    resultados = [{"title": "T1", "href": "https://um.exemplo", "body": "corpo"},
                  {"title": "T2", "href": "https://dois.exemplo", "body": "corpo 2"}]
    monkeypatch.setattr(main, "DDGS", lambda: type("D", (), {"text": lambda s, *a, **k: resultados})())
    monkeypatch.setattr(main, "_ler_fontes", lambda r: "")
    reg = citacoes.RegistroFontes()
    monkeypatch.setattr(citacoes, "REGISTRO", reg)
    saida = main.busca_web.run(query="x")
    assert "[S1] T1" in saida and "[S2] T2" in saida and "[S1]" in saida.splitlines()[0]


def test_ler_pagina_web_entrega_o_id(monkeypatch):
    reg = citacoes.RegistroFontes()
    monkeypatch.setattr(citacoes, "REGISTRO", reg)
    monkeypatch.setattr(main, "_url_segura", lambda url: None)
    raspador = type("R", (), {"run": lambda self, **k: "Uma frase completa de conteúdo para ler aqui."})()
    monkeypatch.setattr(main, "_raspador", raspador)
    saida = main.ler_pagina_web.run(url="https://exemplo.com/a")
    assert saida.startswith("[S1] Conteúdo de https://exemplo.com/a")
    assert reg.todas()["S1"].url == "https://exemplo.com/a"


def test_conferir_entrega_prosa_usa_as_fontes_do_job(monkeypatch):
    reg = citacoes.RegistroFontes()
    monkeypatch.setattr(citacoes, "REGISTRO", reg)
    monkeypatch.delenv("NCX_CONFERIR_LASTRO", raising=False)
    reg.registrar("https://antiga", "x")      # de outro job
    marco = reg.marco()
    reg.registrar("https://deste-job", "y")   # S2
    texto, info = main.conferir_entrega(
        "# Relatório\n\nFato [S2]. Outro [S1].", "Explique a teoria dos jogos", marco_fontes=marco
    )
    assert info["citacoes"]["inexistentes"] == ["S1"]
    assert "- [S2] https://deste-job" in texto


# --------------------------------------------------------------------------
# Código gerado testado por código
# --------------------------------------------------------------------------
def test_checar_codigo_bom_com_main_roda():
    problemas, passos = conferir_codigo.checar(
        'def f():\n    return 2\n\nif __name__ == "__main__":\n    print(f())\n'
    )
    assert problemas == [] and "py_compile ok" in passos and "execução ok" in passos


def test_checar_erro_de_sintaxe_para_no_py_compile():
    problemas, passos = conferir_codigo.checar("def f(:\n    pass\n")
    assert problemas and problemas[0].startswith("py_compile")
    assert passos[-1] == "py_compile falhou"


def test_checar_nome_indefinido_pelo_ruff():
    if conferir_codigo._ruff() is None:
        pytest.skip("ruff não instalado")
    problemas, _ = conferir_codigo.checar("def f():\n    return nao_existe\n")
    assert any("F821" in p for p in problemas)


def test_checar_erro_em_execucao():
    problemas, _ = conferir_codigo.checar(
        'if __name__ == "__main__":\n    raise SystemExit("quebrou")\n', rodar=True
    )
    assert problemas and "execução (exit 1)" in problemas[0] and "quebrou" in problemas[0]


def test_checar_estourar_o_tempo_nao_e_erro(monkeypatch):
    monkeypatch.setattr(conferir_codigo, "TEMPO_LIMITE", 1)
    problemas, passos = conferir_codigo.checar(
        'import time\nif __name__ == "__main__":\n    time.sleep(5)\n', tempo_limite=1
    )
    assert problemas == [] and any("passou de 1s" in p for p in passos)


def test_checar_execucao_desligada():
    problemas, passos = conferir_codigo.checar(
        'if __name__ == "__main__":\n    raise SystemExit(1)\n', rodar=False
    )
    assert problemas == [] and any("desligada" in p for p in passos)


def test_execucao_roda_numa_pasta_temporaria(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    conferir_codigo.checar(
        'if __name__ == "__main__":\n    open("sujeira.txt", "w").write("x")\n', rodar=True
    )
    assert not (tmp_path / "sujeira.txt").exists()


def test_testar_faz_um_unico_passe_de_correcao():
    prompts = []

    def corrigir(prompt):
        prompts.append(prompt)
        return "Aqui está:\n```python\ndef f():\n    return 1\n```"

    res = conferir_codigo.testar("def f(:\n    return 1\n", corrigir, rodar=False)
    assert res.corrigido and res.ok and res.codigo.startswith("def f():")
    assert len(prompts) == 1 and "py_compile" in prompts[0] and "def f(:" in prompts[0]
    assert res.problemas_antes


def test_testar_descarta_correcao_que_nao_resolve():
    res = conferir_codigo.testar("def f(:\n", lambda p: "```python\ndef g(:\n```", rodar=False)
    assert not res.corrigido and res.codigo == "def f(:\n"
    assert "correção descartada (não resolveu)" in res.passos


def test_testar_codigo_bom_nem_chama_o_llm():
    chamado = []
    res = conferir_codigo.testar("x = 1\n", lambda p: chamado.append(p) or "", rodar=False)
    assert res.ok and chamado == []


def test_testar_llm_que_falha_nao_derruba():
    def quebra(_):
        raise RuntimeError("Ollama caiu")

    res = conferir_codigo.testar("def f(:\n", quebra, rodar=False)
    assert not res.ok and any("correção falhou" in p for p in res.passos)


def test_prompt_de_correcao_tem_teto():
    prompt = conferir_codigo.prompt_correcao("x" * 50_000, ["e" * 5_000])
    assert len(prompt) < conferir_codigo.MAX_CODIGO_NO_PROMPT + conferir_codigo.MAX_ERRO_NO_PROMPT + 500


class _LLMQueCorrige:
    def __init__(self):
        self.prompts = []

    def call(self, prompt):
        self.prompts.append(prompt)
        return "```python\nprint('ok')\n```"


def test_conferir_entrega_python_corrige_pelo_llm(monkeypatch):
    monkeypatch.setenv("NCX_RODAR_CODIGO", "0")
    llm = _LLMQueCorrige()
    texto, info = main.conferir_entrega(
        "```python\nprint('ok'\n```", "Crie um script e salve como ola.py", llm=llm
    )
    assert texto == "print('ok')" and info["codigo"]["corrigido"] and len(llm.prompts) == 1


def test_conferir_entrega_shell_nao_e_testado():
    bruto = "#!/bin/bash\necho oi\n"
    texto, info = main.conferir_entrega(bruto, "Crie um script bash")
    assert texto == bruto and info == {}


def test_vai_ser_python_segue_a_regra_do_salvar():
    assert main._vai_ser_python("qualquer", "salve como app.py")
    assert not main._vai_ser_python("print(1)", "salve como app.sh")
    assert main._vai_ser_python("import os\nprint(os.name)", "crie um script")
    assert not main._vai_ser_python("Um texto em prosa sobre IA.", "escreva um artigo")
