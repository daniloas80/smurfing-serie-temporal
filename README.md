# Detecção antecipada de smurfing a partir da série temporal de atividade de contas

Trabalho final da disciplina **Tópicos Especiais ESSC — IA Aplicada a Séries Temporais** (PPGCC UERN/UFERSA).
Autor: Danilo Silva.

Pergunta: olhando as últimas 48h de atividade de uma conta (blocos de 6h), é possível prever se ela vai
iniciar um padrão de **fan-out** (uma origem espalhando dinheiro para muitos destinos novos) nas próximas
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
.venv/bin/python -m src.consolidar      # tabelas e figuras
```

Sementes fixas (`SEED = 42`); `--sementes 1,2,3` repete XGBoost e redes no dado bruto para medir a variação.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/` | código (pipeline, base de sequências, experimentos, avaliação) |
| `relatorios/` | relatórios em Markdown por etapa e figuras |
| `resultados/` | métricas de cada execução (JSON) e históricos de treino |
| `PLANO_ADEQUACAO.md` | plano de adequação ao enunciado do Trabalho Final |
| `RASTREABILIDADE.md` | ligação de cada passo com o problema e com as técnicas da disciplina |
