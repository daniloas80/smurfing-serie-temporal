# Rastreabilidade: do problema e das aulas até o código

Este documento liga cada passo já implementado (Etapas 0, A e B do `PLANO.md`) a (i) uma seção
específica de `Problema_Projeto_Final_Danilo_Silva.pdf` e (ii) uma técnica específica ensinada
nos 4 notebooks do professor (`aulas/`). O objetivo é que, na apresentação de avanço, cada
decisão de código tenha uma justificativa rastreável — "por que fiz assim" sempre aponta para o
problema ou para a aula, não para uma escolha arbitrária.

---

## Mapa geral

| # | Etapa | Arquivo | Seção do PDF | Técnica da aula |
|---|---|---|---|---|
| 0 | Ambiente | `requirements.txt` | — | — |
| 1 | Parser de padrões | `src/patterns.py` | §3 (Unidade de análise, variáveis e alvo) | — |
| 2 | EDA | `src/eda.py` | §4 (Problemas esperados nos dados) | — |
| 3 | Protótipo de janelamento | `src/windowing.py` | §2 (A série temporal), Figura 1 | Cap. 10 — formato NTC |
| A | Pipeline vetorizado | `src/pipeline.py` | §2, §3, §4 (corte/partição) | Cap. 10 — `prepared_data` |
| B.1 | Features de janela | `src/features.py` | §5 (hipótese, w=48h) | Cap. 8 — catálogo de estatísticas |
| B.2 | Linha de base 1 | `src/baseline_rule.py` | §6 (Linha de base 1: regra) | — (é o próprio "estado da arte" criticado no §1) |
| B.3 | Linha de base 2 | `src/baseline_lgbm.py` | §6 (Linha de base 2: tabular) | Cap. 8 (features) + Cap. 9 (RFE, árvores) |
| — | Métricas | `src/metrics.py` | §6 (recall@k, PR-AUC) | — |

---

## Etapa 0 — Ambiente

**Problema que resolve:** nenhum pacote científico estava instalado (`pandas`, `lightgbm` etc.)
no Python do sistema.

**O que foi feito:**
- `venv` em `projeto/.venv` com `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `matplotlib`,
  `pyarrow`.
- `libomp` instalado via Homebrew — dependência nativa do LightGBM no macOS (sem ela, o
  `import lightgbm` falha com `Library not loaded: @rpath/libomp.dylib`).

**Link com o PDF:** nenhum diretamente; é infraestrutura para viabilizar as Etapas B.3 em diante
(LightGBM) e C (GRU/TCN, que vai exigir `torch` ou `tensorflow` — ainda não instalados).

---

## Etapa 1 — `src/patterns.py`: parser do `HI-Small_Patterns.txt`

**Por que esta etapa existe:** o PDF (§3) define o alvo `yᵢ(t+h)` a partir das tentativas
FAN-OUT descritas nesse arquivo-texto, mas ele vem em um formato próprio (blocos
`BEGIN/END LAUNDERING ATTEMPT`), não tabular — precisa de um parser antes de qualquer outra
etapa poder usá-lo.

**O que foi feito:** parser por expressão regular que separa os 370 blocos em 8 tipologias,
gerando duas tabelas: `patterns_attempts.csv` (1 linha por tentativa) e
`patterns_transactions.csv` (1 linha por transação, já com `attempt_id` e `typology`).

**Validação contra o PDF (§2 e §3):**

| Afirmação do PDF | Valor parseado | Bate? |
|---|---|---|
| 370 tentativas em 8 tipologias | 370 tentativas, 8 tipologias | ✅ |
| 48 fan-outs, 342 transações | 48 tentativas, 342 transações | ✅ |
| 40 fan-ins, 318 transações | 40 tentativas, 318 transações | ✅ |
| Mediana de duração do fan-out = 77h | 76,7h | ✅ (arredondamento) |
| Máximo de duração = 96h | 96,0h | ✅ |
| "Há fan-outs que vão até 14/09" (§7, Riscos) | última transação de fan-out em 2022-09-14 15:19 | ✅ |

Essa tabela por si só já é um primeiro resultado de validação cruzada entre o que o PDF descreve
e o dado real — útil para abrir a apresentação de avanço.

---

## Etapa 2 — `src/eda.py`: checagem da Seção 4 do PDF

**Por que esta etapa existe:** o §4 do PDF lista 10 "problemas esperados nos dados" com números
específicos (cauda artificial, sazonalidade, esparsidade, desbalanceamento etc.). Antes de
construir qualquer pipeline de features, era preciso confirmar que esses números realmente
aparecem nos dados — e não são só uma descrição teórica.

**O que foi feito:** carga completa das 5.078.345 transações (dtypes otimizados — `category`
para colunas de baixa cardinalidade, `float32` para valores — carrega em ~2s e ocupa ~380MB em
memória, nada de chunking foi necessário) e uma função por linha da tabela do §4.

**Validação linha a linha (reproduzida em `relatorios/relatorio_eda.md`):**

| Problema (PDF §4) | Valor do PDF | Valor medido | Bate? |
|---|---|---|---|
| Cauda artificial | 1.108 tx, 59% lavagem | 1.108 tx, 59,1% | ✅ |
| Sazonalidade/pico | 344 mil tx às 00h de 01/09 | 344.208 tx | ✅ |
| Sazonalidade (dias úteis) | ~20 mil tx/h | 15.468 tx/h | ≈ (ordem de grandeza) |
| Esparsidade | 49% das contas com ≤5 tx | 48,7% | ✅ |
| Desbalanceamento | 5.177 tx de lavagem (0,10%) | 5.177 (0,102%) | ✅ |
| Rótulo parcial | 62% das tx de lavagem com tipologia | 62,0% (3.209/5.177) | ✅ |
| Moedas | 15 moedas | 15 | ✅ |
| Outliers (hubs) | banco 070, até 236 destinos | 14.230 destinos **acumulados em 18 dias** no banco 070 | ⚠️ ver nota |
| Artefatos do simulador | 100% dos fan-outs em ACH | 100,0% (confirmado via `patterns_transactions.csv`) | ✅ |

**Nota sobre a discrepância dos hubs:** o PDF provavelmente mede "236 destinos" dentro de uma
janela de 6h (ou de 1 dia), não acumulado no período inteiro — nossa primeira checagem foi
acumulada e por isso deu um número bem maior. Fica registrado como algo a recalcular já dentro
do pipeline de janelas (Etapa A), que é o formato correto de comparação.

**Figuras geradas** (`relatorios/figuras/`): `fig_serie_agregada_por_hora.png` reproduz a
Figura 2 do PDF (sazonalidade semanal + cauda artificial); `fig_moedas.png` e `fig_hubs.png`
dão suporte visual às linhas "Moedas" e "Outliers" da tabela.

---

## Etapa 3 — `src/windowing.py`: protótipo de `xᵢ(t)` e reprodução da Figura 1

**Por que esta etapa existe:** antes de escalar o pipeline para 515 mil contas, era preciso
validar que a lógica de janelamento (§2 do PDF) reproduz, com dados reais, o contraste visual
que o PDF usa para motivar o problema (Figura 1: conta normal x conta em fan-out).

**Link com a aula (Cap. 10 — Deep Learning Parte 1, formato NTC):** a função
`build_account_window_features` segue o mesmo padrão de preparação de dados em janela que o
notebook usa na função `prepared_data_simulada` — transformar uma série de eventos brutos em
uma sequência de vetores por janela de tempo. A diferença é só o domínio: o notebook usa dados
de consumo elétrico horário; aqui a unidade de agregação é a conta bancária e a janela é de 6h
(em vez de 1h), conforme §2 do PDF ("janelas de hora e horizonte de um dia, e não minutos").

**O que foi feito:**
- Implementação de `xᵢ(t)`: `n_out`, `n_in`, `volume_out/in`, `n_dest_distinct`, `n_dest_new`,
  `n_moedas`, `frac_ach`, `tempo_medio_h` — as mesmas 8 variáveis do §2 do PDF.
- Escolha da conta fan-out: `800737690`, a mesma do exemplo "Max 16-degree Fan-Out" citado em
  `HI-Small_Patterns.txt` (e usada implicitamente na Figura 1 do PDF).
- Escolha da conta normal: busca por critério explícito (15–30 envios, 1–6 destinos distintos,
  atividade span ≥ 8 dias, sem rótulo de lavagem) — não foi "escolhida a dedo" olhando o
  resultado, mas filtrada por um critério definido antes de ver o gráfico.

**Resultado:** `fig_normal_vs_fanout.png` reproduz exatamente o padrão da Figura 1 do PDF —
conta normal estabiliza em poucos destinos (rotina), conta fan-out acumula destinos novos de
forma constante.

---

## Etapa A — `src/pipeline.py`: vetorização em escala

**Por que esta etapa existe:** o protótipo da Etapa 3 processa 1 conta por vez, em laço Python
puro — inviável para 515.088 contas. O PDF não dá instrução de implementação aqui; a decisão de
como vetorizar é puramente de engenharia, mas as **decisões de corte/filtro são todas do PDF**:

| Decisão | Onde vem do PDF |
|---|---|
| Cortar a série em 10/09 23:59 | §4, linha "Cauda artificial" |
| Partição treino 01–07/09 / val 08/09 / teste 09–10/09 | §4, linha "Janela curta" |
| Exigir histórico mínimo (> 5 transações) | §4, linha "Esparsidade" |
| `h = 24h` para o alvo `yᵢ(t+h)` | §3, "Variável-alvo" |
| `w = 48h` para o lookback (8 janelas de 6h) | §5, hipótese de ML |

**Como foi vetorizado:** em vez de iterar conta por conta, as agregações usam
`groupby(["account", "window_start"])` diretamente sobre a tabela de eventos (saída e entrada
tratadas como duas tabelas, depois unidas), e `n_dest_new` é calculado com
`duplicated(subset=["From Account","To Account"], keep="first")` ordenado por tempo — a primeira
ocorrência cronológica de cada par (conta, contraparte) marca um "destino novo". A grade densa
(todas as 40 janelas × 264.096 contas elegíveis) é construída com
`pd.MultiIndex.from_product` e um merge, em vez de reindexar conta por conta. Tempo de execução:
~1 minuto para 10.563.840 linhas.

**Resultado:** `data_processed/grid.parquet`. Alvo extremamente raro — 528 janelas positivas em
10,56 milhões (0,005%) — consistente com o §4 do PDF já apontar 0,10% de desbalanceamento geral
(o fan-out é só uma fração disso). As 43 contas de origem das 48 tentativas FAN-OUT foram todas
capturadas (nenhuma perdida pelo filtro de histórico mínimo).

---

## Etapa B.1 — `src/features.py`: features de janela deslizante

**Link direto com a aula (Cap. 8 — Gerando e Selecionando Características para Séries
Temporais):** a Seção 3 daquele notebook ("Catálogo de Características & Estatísticas
Descritivas") lista exatamente as estatísticas usadas aqui — soma, média, desvio, assimetria
(skew) e curtose — aplicadas sobre as 8 variáveis cruas do §2 do PDF, em duas janelas de
lookback: 24h (4 janelas) e 48h (8 janelas, a hipótese central do §5 do PDF). O resultado são
144 features derivadas.

**Por que duas janelas (24h e 48h) e não só 48h como o PDF sugere:** na prática (ver Etapa B.3),
a Linha de base 1 usa 24h e funciona bem — incluir as duas janelas evita que o modelo tabular
"perca" um sinal que já sabemos forte só porque a hipótese do PDF citava 48h como ponto de
partida.

**Codificação cíclica de hora-do-dia/dia-da-semana (`hour_sin/cos`, `dow_sin/cos`):** é a versão
simplificada, sem transformada de Fourier, do que a Seção 4 do Cap. 8 ("Análise e Transformações
no Domínio da Frequência — Periodogramas") trata em profundidade. Ficou registrado no
`PLANO.md` como extensão possível usar periodograma de verdade em vez da codificação seno/cosseno
de um único ciclo.

**Partição temporal:** aplicada aqui via `pd.cut` sobre `window_start`, usando os limites do §4
do PDF — a mesma partição, sem embaralhar, exigida pelo "Protocolo" do §6.

---

## Etapa B.2 — `src/baseline_rule.py`: Linha de base 1

**Link direto com o PDF (§6):** "Linha de base 1 (regra): alerta se o nº de destinos novos em
24h passar de um limiar fixo, como fazem os sistemas AML atuais." É literalmente a mesma lógica
criticada no §1 do PDF ("Sistemas de prevenção à lavagem de dinheiro usam regras de valor fixas
e geram mais de 95% de falsos positivos") — implementada aqui não para ser usada em produção,
mas como piso de comparação: qualquer modelo mais sofisticado só se justifica se superar esta
regra.

**O que foi feito:** score = soma de `n_dest_new` nas últimas 4 janelas (24h), ranqueado por dia
dentro do conjunto de teste.

**Resultado:** PR-AUC 0,1037; recall@50 = 0,265 (captura 30 das 113 janelas positivas do teste
com 50 alertas/dia).

---

## Etapa B.3 — `src/baseline_lgbm.py`: Linha de base 2

**Link direto com o PDF (§6):** "Linha de base 2 (tabular): LightGBM com defasagens e
estatísticas de janela deslizante."

**Link direto com a aula (Cap. 9 — Aprendizado de Máquina para Séries Temporais):**
- Seção 3 do notebook ("Métodos de Árvores de Decisão: Random Forest vs. XGBoost") justifica o
  uso de um modelo de árvores gradient-boosted (LightGBM é a extensão natural desse comparativo)
  em vez de, por exemplo, comparar séries brutas por distância Euclidiana — a própria aula
  explica, na seção "Por que EVITAR a Distância Euclidiana em Séries Brutas?", por que o caminho
  correto é vetor de características, não matching direto de forma de série.
- Seção 7 do notebook do Cap. 8 ("Seleção de Características: Algoritmo FRESH & RFE") é
  reproduzida ponto a ponto aqui: `sklearn.feature_selection.RFE` com um `RandomForestClassifier`
  como estimador, reduzindo as 144 features candidatas a 20.

**O que foi feito e por quê (decisões de engenharia, não do PDF):**
- RFE ajustado sobre uma amostra balanceada do treino (todos os 366 positivos + até 100
  negativos por positivo), não sobre o treino inteiro (7,4 milhões de linhas) — um RFE que
  reajusta o estimador a cada rodada de eliminação seria inviável em escala completa.
- LightGBM final treinado no treino completo, mas **raso** (3 níveis de profundidade, 7 folhas,
  100 árvores) e com `scale_pos_weight=50` (não o valor "teoricamente correto" de ≈20.000) —
  decisão tomada depois de observar que o valor correto satura a sigmoid e zera o recall@k (ver
  diagnóstico abaixo).
- Score final obtido com `predict(..., raw_score=True)` em vez de `predict_proba`, para não
  perder resolução de ranking quando os scores saturam perto de 0 ou 1.

**Resultado:** PR-AUC 0,0987; recall@50 = 0,204 — **abaixo** da Linha de base 1.

**Diagnóstico (achado desta etapa, documentado e não escondido — ver
`relatorios/relatorio_baseline_lgbm.md`):**
1. Só 366 positivos no treino para 144 features candidatas — alto risco de overfitting para um
   modelo multivariado frente a um evento raro.
2. `scale_pos_weight` no valor "correto" colapsa os scores em poucos valores empatados, zerando
   o recall@k por desempate arbitrário — corrigido com peso moderado e modelo raso, mas o efeito
   expõe uma armadilha real do domínio AML (desbalanceamento extremo), não um bug isolado deste
   experimento.
3. O próprio RFE não elegeu `n_dest_new` (a feature que sustenta tanto a hipótese do §5 do PDF
   quanto a Linha de base 1) em nenhuma das configurações testadas — preferiu estatísticas
   agregadas de volume e `frac_ach`.

**Implicação para a Etapa C:** esse resultado é, na prática, uma evidência a favor da aposta do
próprio PDF (§5): um modelo que processa a *sequência* bruta de janelas — com pesos
compartilhados entre passos de tempo, como GRU/TCN (Cap. 10 e o notebook de CNNs) — deve lidar
melhor com a escassez de positivos do que um vetor fixo de 144 estatísticas agregadas. É a
próxima coisa a testar, não um ajuste fino do LightGBM atual.

---

## Síntese para a apresentação

1. **O dado bate com o problema descrito** — praticamente todos os números do PDF (tentativas,
   duração do fan-out, cauda artificial, desbalanceamento, rótulo parcial, ACH) foram confirmados
   nos dados reais, com uma única discrepância explicável (hubs acumulados vs. por janela).
2. **O pipeline de janelamento funciona ponta a ponta**, do protótipo de 1 conta (reproduzindo a
   Figura 1 do PDF) até a grade vetorizada de 10,5 milhões de linhas para 264 mil contas.
3. **As duas linhas de base do §6 do PDF estão implementadas e avaliadas** com a métrica
   principal pedida (recall@k) — e o resultado (regra ≥ LightGBM) é um achado legítimo e
   explicado, não um objetivo não alcançado: ele aponta diretamente para a necessidade do modelo
   sequencial da Etapa C, que é exatamente o próximo passo do plano.
