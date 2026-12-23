# Changelog

O que mudou no NexusCortex (Cortexus), do ponto de vista de quem usa. O
histórico anterior a este arquivo está no `git log` (níveis 1 a 6, até o
Estúdio de Podcast e a API só no loopback, 2026-11-19).

## Ainda sem versão

### Fila de um job por vez e capítulos por bloco (2026-12-23)

- **Fila de um job por vez** (`fila.py`): `/agencia`, `/podcast`,
  `/podcast/roteiro`, `/recap` e `/critica` entram numa fila única e rodam
  um de cada vez, na ordem de chegada (dois jobs juntos disputavam a GPU e
  ficavam os dois lentos). Na fila, o `/status` traz `posicao_fila` (1 = o
  próximo) e `na_frente` (os que esperam antes + o que está rodando);
  `GET /fila` mostra o job rodando e os que esperam. O Estúdio e o painel
  mostram "N job(s) na frente", e no painel a espera na fila não conta no
  timeout. A fachada `/v1` e o `/v1/nexus-assist` (síncronos) ficam fora.
- **Revisão semanal na mesma fila:** com a API no ar (`GET /fila` responde em
  `NCX_API`, padrão `http://127.0.0.1:8000`), `python recap.py` manda o
  pedido para o `POST /recap` e acompanha pelo `/status`, em vez de disputar
  a GPU. `--local` roda aqui mesmo; `--raiz` também (a API só usa a pasta
  configurada nela).
- **Capítulos por bloco, no `notas.md`:** o roteiro marca cada bloco com uma
  linha `## título` (o parser não lê como fala), e o episódio sai com um
  `notas.md` na pasta dele: duração, o minuto em que cada bloco começa e as
  fontes (URLs) da pauta. O `/podcast/roteiro` devolve o roteiro com as
  marcas e a lista `fontes`, que o Estúdio reenvia com o roteiro editado. Na
  revisão semanal em roteiro, um capítulo por projeto, marcado por código (a
  fala que cita o projeto primeiro abre o capítulo dele). Os capítulos **não
  vão para dentro do MP3**: o player usado hoje não mostra capítulos.
- Testes: 438 → 455 (+1 pulado), sem rede e sem Ollama.

### Volume de podcast e recap mais honesto (2026-12-22)

- **Volume no padrão de podcast:** o MP3 do Estúdio sai com o `loudnorm` do
  FFmpeg (-16 LUFS integrados, pico real -1,5 dBTP, LRA 11), na mesma taxa
  do WAV. Todo episódio no mesmo volume, sem mexer no player. Se o encode com
  o filtro falhar (visto com áudio mudo curto), sai sem ele, como antes.
- **Recap ignora o que não é trabalho:** a coleta não conta mais
  `docs/brainstorm/` (o planejamento fora do git) como "alterado sem commit";
  a lista é `IGNORAR_NO_STATUS` no `recap.py`.
- Testes: 432 → 438 (+1 pulado sem ruff no venv), sem rede e sem Ollama.

### Rotina semanal e conferências por código (2026-12-15)

- **Dicionário de pronúncia** (`pronuncia.json` + `pronuncia.py`): siglas,
  termos ingleses, versões por extenso e identificadores quebrados antes da
  síntese, com limite de palavra. O estúdio lista os termos do roteiro que
  ainda faltam no dicionário (`termos_sem_pronuncia`).
- **Episódio cai no player:** o MP3 sai com tags ID3v2.3 (título com a data,
  álbum, gênero Podcast) e uma capa gerada; `podcast.py --album ... --player`
  (ou `"enviar_ao_player": true` na API) copia para
  `NCX_PASTA_PLAYER/<álbum>/`.
- **Alarme de GPU lenta** (`gpu.py`): mede o tok/s antes de cada job
  (CLI e API), recarrega o modelo uma vez e não começa se continuar lento.
- **Jobs gravados em SQLite** (`storage.py`): histórico por etapa em
  `output/jobs.sqlite3`; `/status` acha jobs antigos depois de reiniciar,
  job em andamento numa queda vira `interrompido`, `GET /jobs/historico`.
- **Citação com ID curto conferida** (`citacoes.py`): fontes como `[S1]`,
  IDs inventados marcados, seção "Fontes" montada pelo código; conferência
  por similaridade opcional (`NCX_CONFERIR_LASTRO=1`).
- **Código gerado é testado por código** (`conferir_codigo.py`):
  `py_compile`, ruff e execução com tempo limite, e um passe de correção.
- **Revisão semanal:** tempo de cada etapa e `_etapas.md` com a saída de cada
  agente, para conferir o Crítico contra os commits.
- Testes: 346 → 432 (+1 pulado sem ruff no venv), todos sem rede e sem Ollama.

### Equipe ampliada: três especialistas novos

- **Revisor de Projetos** — a revisão semanal dos projetos pessoais (conceito
  SYS-16 R.E.C.A.P.). `python recap.py` lê o `git log` dos últimos 7 dias de
  cada pasta em `PersonalProjects`, as alterações ainda sem commit e a linha
  do projeto no `PROJECTS.md`, e escreve um relatório: o que andou, como isso
  se compara ao próximo passo anotado, um palpite de próximo passo e quem está
  parado. Sai em `output/recap/`. `--so-coletar` mostra só os dados, sem
  Ollama; `--dias` muda a janela; `--raiz` / `NCX_PROJETOS` mudam a pasta.
- **Crítico de Texto** — confere um texto contra uma referência (fidelidade,
  clareza, língua) e devolve a lista de problemas e a versão revisada. Na
  revisão semanal, ele recebe os mesmos dados do Revisor e corta progresso que
  não está nos commits. Sozinho: `python critica.py arquivo.md [--foco ...]
  [--referencia fatos.md]`, saída em `output/critica/`.
- **Roteirista do Podcast Semanal** — com `python recap.py --roteiro`, a
  revisão vira um diálogo `Rafa: ... / Bruno: ...`, já normalizado pelo parser
  do Estúdio; `python podcast.py <roteiro> --motor piper` narra.
- **API:** `GET /recap/coleta?dias=7` (só os dados, sem Ollama), `POST /recap`
  e `POST /critica`, com o mesmo contrato do `/agencia` (job_id na hora,
  `/status`, webhook opcional). A pasta de projetos é sempre a do servidor —
  a API não aceita caminho vindo do cliente.
- Os agentes novos não têm ferramentas: os fatos entram no prompt coletados
  por código, com teto de tamanho para caber no contexto de 8k do qwen 7B.

### Manutenção

- **Ruff com config** (`ruff.toml`): regras E4/E7/E9/F, o mesmo padrão da
  OuroborosEngine e do BulletHell; `output/` (scripts gerados pela agência)
  fica fora. `ruff check .` limpo (saiu um import morto nos testes).
- Testes: 302 → 346, todos sem rede e sem Ollama.
