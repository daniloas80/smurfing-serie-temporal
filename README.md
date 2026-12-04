# Detecção antecipada de smurfing a partir da série temporal de atividade de contas

Trabalho final da disciplina **Tópicos Especiais ESSC — IA Aplicada a Séries Temporais** (PPGCC UERN/UFERSA).
Autor: Danilo Silva.

Pergunta: olhando as últimas 48h de atividade de uma conta (blocos de 6h), é possível prever se ela vai
praticar um padrão de **fan-out** (uma origem espalhando dinheiro para muitos destinos novos) nas próximas
6h, 12h, 18h e 24h?

Dados: [AMLworld HI-Small](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
(Altman et al., 2023): 5,08 milhões de transações sintéticas, 01–18/09/2022, com as tentativas de lavagem
rotuladas por tipologia.

## Protocolo

- Resolução: blocos de 6h; período 01–10/09 (40 blocos); histórico de entrada de 8 blocos (48h).
- Divisão estritamente cronológica: treino 01–07/09, validação 08/09, teste 09–10/09.
- Anti-vazamento: elegibilidade causal das contas (mais de 5 transações **até** o bloco t), médias móveis
  só para trás, perfil sazonal e z-score ajustados só no treino, limiar de decisão escolhido na validação.
- Alvos: `y_h1..y_h4` (fan-out no bloco t+h) e `y` (fan-out em algum momento das próximas 24h).
- Ablação: `bruto`, `t1` (decomposição causal tendência/sazonal/resíduo), `t2` (FFT passa-baixa na janela),
  `t1t2`.
- Modelos: baselines ingênuos (persistência, sazonal, regra 24h), 1-NN + DTW, Árvore de Decisão, XGBoost,
  CNN-1D, WaveNet, SimpleRNN, LSTM, GRU, híbrido Conv1D+GRU e DLinear (bônus).
- Métricas: PR-AUC, recall@k por dia (k = 10, 20, 50), F1 e acurácia balanceada; curva por horizonte.

## Como reproduzir

Requer Python 3.12 e os arquivos `HI-Small_Trans.csv` e `HI-Small_Patterns.txt` em `data_links/`.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m src.patterns        # rótulos das tentativas de lavagem
.venv/bin/python -m src.eda             # análise exploratória
.venv/bin/python -m src.pipeline        # grade conta × bloco de 6h, alvos e elegibilidade causal
.venv/bin/python -m src.dataset         # base de sequências
.venv/bin/python -m src.exp_tabulares   # baselines ingênuos, Árvore e XGBoost (4 variantes)
.venv/bin/python -m src.exp_profundos   # redes neurais + DLinear (4 variantes)
.venv/bin/python -m src.exp_dtw         # 1-NN + DTW em amostra estratificada
.venv/bin/python -m src.exp_tabulares --sementes 1,2,3   # XGBoost no dado bruto, outras sementes
.venv/bin/python -m src.exp_profundos --sementes 1,2,3   # redes no dado bruto, outras sementes
.venv/bin/python -m src.consolidar      # tabelas e figuras
# comitês de máquinas
.venv/bin/python -m src.comites.via2 base          # 9 modelos da Etapa C, 4 variantes
.venv/bin/python -m src.comites.via2 bagging
.venv/bin/python -m src.comites.via3 individuais   # 10 famílias novas sobre o vetor achatado
.venv/bin/python -m src.comites.via3 bagging
.venv/bin/python -m src.comites.heterogeneos       # votação e stacking
.venv/bin/python -m src.comites.consolidar         # quadro comparativo
```

Sementes fixas (`SEED = 42`); `--sementes 1,2,3` repete XGBoost e redes no dado bruto para medir a variação.
A reprodução completa ocupa cerca de 12 GB em `data_processed/` (scores da Etapa C e dos comitês).

## Google Colab

Os mesmos passos estão em notebooks prontos para o Colab, em `notebooks/`. Execute-os em ordem: cada um monta
o Google Drive, clona este repositório em `MyDrive/smurfing-serie-temporal` e continua do ponto em que o
anterior parou. O primeiro baixa o dataset do Kaggle, se ele ainda não estiver no Drive.

| Notebook | Etapa |
|---|---|
| [01_dados_e_pipeline](https://colab.research.google.com/github/daniloas80/smurfing-serie-temporal/blob/main/notebooks/01_dados_e_pipeline.ipynb) | padrões, EDA, grade e base de sequências |
| [02_modelos_tabulares_e_dtw](https://colab.research.google.com/github/daniloas80/smurfing-serie-temporal/blob/main/notebooks/02_modelos_tabulares_e_dtw.ipynb) | baselines, Árvore, XGBoost e 1-NN + DTW |
| [03_modelos_profundos](https://colab.research.google.com/github/daniloas80/smurfing-serie-temporal/blob/main/notebooks/03_modelos_profundos.ipynb) | redes neurais e DLinear |
| [04_consolidacao_etapa_c](https://colab.research.google.com/github/daniloas80/smurfing-serie-temporal/blob/main/notebooks/04_consolidacao_etapa_c.ipynb) | tabelas e figuras |
| [05_comites](https://colab.research.google.com/github/daniloas80/smurfing-serie-temporal/blob/main/notebooks/05_comites.ipynb) | comitês (Via 2, Via 3, heterogêneos) |

Os notebooks são gerados a partir de `src/` por `python notebooks/gerar_notebooks.py`; rode-o de novo após
alterar o código.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/` | código (pipeline, base de sequências, experimentos, avaliação) |
| `src/comites/` | comitês de máquinas (bagging, votação e stacking) |
| `notebooks/` | os mesmos experimentos em notebooks para o Google Colab |
| `resultados/` | métricas de cada execução (JSON) e históricos de treino |
| `PLANO_ADEQUACAO.md` | plano de adequação ao enunciado do Trabalho Final |
| `RASTREABILIDADE.md` | ligação de cada passo com o problema e com as técnicas da disciplina |
