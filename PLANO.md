# Plano de Desenvolvimento — Detecção antecipada de smurfing (fan-out) via série temporal de atividade de contas

PCC0068 – IA aplicada a séries temporais / PPGCC-UFERSA
Base: `Problema_Projeto_Final_Danilo_Silva.pdf` · Dataset: AMLworld HI-Small (Altman et al., 2023)

---

## 1. Recapitulando o problema

- **Unidade de análise:** conta bancária (515.088 contas).
- **Série temporal:** `xᵢ(t)`, vetor agregado em janelas de 6h, por conta: nº de transferências
  de entrada/saída, volume, nº de destinos distintos, **nº de destinos novos**, nº de moedas
  distintas, fração por formato de pagamento, tempo médio entre transações.
- **Alvo:** `yᵢ(t+h) = 1` se a conta emite, em `(t, t+h]`, uma transferência de uma tentativa
  **FAN-OUT** do arquivo de padrões, `h = 24h`.
- **Hipótese:** `xᵢ(t−48h : t)` permite estimar `yᵢ(t+24h)` — detectar o fan-out antes de ele terminar.
- **Modelos previstos:** regra fixa (baseline) → LightGBM tabular (baseline) → GRU/TCN sequencial.
- **Métrica principal:** recall@k (k alertas/dia) + PR-AUC + antecedência média de detecção.
- **Protocolo:** partição temporal estrita — treino 01–07/09, validação 08/09, teste 09–10/09.

## 2. O que as aulas do professor trazem para este projeto

Analisei os 4 notebooks baixados em `aulas/` (capítulos 8, 9 e 10 de Nielsen, *Practical Time
Series Analysis*, mais um notebook dedicado a CNNs para séries temporais). O mapeamento direto
com as etapas do projeto:

| Aula | Técnica central | Onde entra no projeto |
|---|---|---|
| **Cap. 8 — Feature Engineering** | Catálogo de estatísticas descritivas (média, desvio, skew, kurtosis), periodogramas (domínio da frequência), geração automática de características (`tsfresh`), seleção de características (RFE, FRESH) | Enriquecer `xᵢ(t)` além das 8 variáveis cruas do PDF: estatísticas de janela deslizante (skew/kurtosis do volume, periodicidade diária/semanal via periodograma) e seleção das características mais discriminantes para o fan-out via RFE antes de alimentar o LightGBM |
| **Cap. 9 — ML clássico** | Random Forest vs. XGBoost para classificação de séries, DTW e outras distâncias "time-aware", clusterização hierárquica, **por que evitar distância Euclidiana em séries brutas** | Justifica teoricamente por que não comparar `xᵢ(t)` bruto por distância Euclidiana — usamos vetor de *features* (abordagem do Cap. 8/9) em vez de matching direto de forma de série. RF/XGBoost como variante/alternativa ao LightGBM na Linha de base 2 |
| **Cap. 10 — Deep Learning Parte 1** | Formato de janela deslizante **NTC** (`prepared_data`), mecanismo de early stopping (`RingBuffer`), rede feedforward simples como primeiro modelo neural | O formato NTC é **exatamente** a formulação de `xᵢ(t−w:t)` do PDF — reaproveitamos o padrão de código `prepared_data` adaptado às nossas janelas de 6h. O FC model serve como sanity check antes do GRU/TCN |
| **CNN para séries temporais** | Conv1D causal, convoluções dilatadas (**WaveNet**), comparação CNN vs. RNN vs. Transformer | O **TCN** citado no plano de modelagem do PDF é, na prática, a arquitetura WaveNet (causal + dilatada) ensinada nessa aula — implementação direta a partir do notebook, adaptando `num_features` para as variáveis de `xᵢ(t)` |

**Conclusão da análise:** o professor já cobriu, em sequência, exatamente o caminho metodológico
que o PDF do problema propõe (features → ML tabular → deep learning sequencial/convolucional).
O projeto não precisa inventar técnica nova — precisa **aplicar** esse pipeline ao domínio AML,
com a particularidade do rótulo raro (0,10%) e da avaliação por `recall@k` com corte temporal.

## 3. Status desta sessão (o que já foi feito)

Ambiente e primeira validação de dados concluídos — ver `relatorios/relatorio_eda.md` e
`relatorios/figuras/`.

1. **Ambiente:** venv em `projeto/.venv` com `pandas`, `numpy`, `scikit-learn`, `lightgbm`,
   `matplotlib`, `pyarrow` (`requirements.txt`). `libomp` instalado via Homebrew (dependência do
   LightGBM no macOS).
2. **`src/patterns.py`** — parser do `HI-Small_Patterns.txt`: 370 tentativas em 8 tipologias.
   Confirma os números do PDF: 48 fan-outs / 342 transações, mediana de duração 76,7h (PDF: 77h),
   máximo 96h, última transação de fan-out em 14/09 (confirma o truncamento mencionado na seção
   "Riscos").
3. **`src/eda.py`** — EDA completa sobre as 5.078.345 transações reais, checando numericamente
   cada linha da Tabela "Problemas esperados nos dados" do PDF: cauda artificial (1.108 tx, 59,1%
   lavagem — bate), sazonalidade semanal, 15 moedas, 48,7% das contas com ≤5 transações, 100% das
   transações de FAN-OUT em ACH, 62,0% de rótulo coberto por tipologia conhecida (bate exatamente
   com o PDF). Duas ressalvas documentadas no relatório (hub por janela de 6h vs. acumulado no
   período; ACH específico de fan-out vs. geral).
4. **`src/windowing.py`** — primeira implementação de `xᵢ(t)` (janelas de 6h) e reprodução da
   **Figura 1 do PDF com dados reais**: conta normal com rotina estável (2 destinos fixos ao longo
   de 9 dias) vs. a conta em fan-out de 16 destinos citada no `Patterns.txt`, que acumula destinos
   novos continuamente — o salto fica visualmente claro em `fig_normal_vs_fanout.png`.

Isso já é suficiente para uma apresentação de avanço: mostra que os dados batem com o problema
descrito e que o pipeline de janelamento funciona ponta a ponta para uma conta.

## 4. Próximas etapas

### Etapa A — Pipeline de janelamento em escala (todas as contas) — ✅ concluída
- `src/pipeline.py`: `xᵢ(t)` vetorizado (groupby/rolling, sem laço Python por conta) para as
  264.096 contas elegíveis (> 5 transações no período), grade densa de 40 janelas de 6h cada
  (10.563.840 linhas), ~1 min de execução.
- `src/features.py`: 144 features derivadas (estatísticas de janela deslizante de 24h e 48h —
  soma, média, desvio, skew, kurtose, máximo — mais codificação cíclica de hora/dia e lag de 1
  janela) e a partição temporal estrita (treino 01–07/09 · val 08/09 · teste 09–10/09).
- `yᵢ(t+24h)` construído a partir das 43 contas de origem das 48 tentativas FAN-OUT —
  todas capturadas (nenhuma perdida pelo filtro de histórico mínimo).
- **Pendente/simplificado nesta primeira versão:** conversão de moeda para USD (hoje os volumes
  somam valores em moeda nativa — ver nota no docstring de `windowing.py`); tratamento explícito
  de hubs como classe à parte; decisão sobre as transações de lavagem sem tipologia (38%) segue
  em aberto.

### Etapa B — Linhas de base — ✅ concluída
- **Baseline 1 (regra, `src/baseline_rule.py`):** soma de destinos novos em 24h. PR-AUC 0,1037,
  recall@50 = 0,265 no teste.
- **Baseline 2 (tabular, `src/baseline_lgbm.py`):** RFE (Cap. 9) seleciona 20 das 144 features
  (Cap. 8) → LightGBM. PR-AUC 0,0987, recall@50 = 0,204 — **não superou a regra simples**.
  Resultado diagnosticado (não escondido) em `relatorios/relatorio_baseline_lgbm.md`: com só 366
  positivos no treino para 144 features candidatas, o modelo multivariado tem alto risco de
  overfitting; o RFE nem sempre elege a feature de maior significado de domínio
  (`n_dest_new`); `scale_pos_weight` no valor "correto" (≈20.000) satura o score e zera o
  recall@k por desempate arbitrário — corrigido com peso moderado (50) e modelo raso.
- Ver `relatorios/relatorio_etapa_b_resumo.md` para a tabela comparativa completa.
- **Implicação para a Etapa C:** reforça a hipótese do PDF de que um modelo que processa a
  *sequência* bruta (pesos compartilhados entre passos de tempo), em vez de um vetor fixo de
  estatísticas agregadas, deve lidar melhor com a escassez de positivos.

### Etapa C — Modelo sequencial
- Implementar o formato NTC (Cap. 10) sobre as janelas de cada conta.
- GRU como primeira sequência recorrente.
- TCN/WaveNet (causal + dilatado, do notebook de CNNs) como segunda arquitetura, comparando
  nº de parâmetros e campo receptivo necessário para cobrir `w = 48h` (8 janelas de 6h).

### Etapa D — Avaliação e análise de erros
- `recall@k`, PR-AUC, antecedência média de detecção (h antes da última transferência do fan-out).
- Checar se o modelo não está apenas aprendendo o artefato do simulador (ACH / autotransferência
  de conversão de moeda, citado na seção de riscos do PDF).
- Análise dos 38% de lavagem sem tipologia: caso difícil vs. exclusão.

### Etapa E — Relatório final e apresentação
- Consolidar resultados, comparação entre os 4 modelos, discussão dos riscos/pontos em aberto já
  listados no PDF (truncamento de fan-outs em 14/09, dados sintéticos vs. blockchain real,
  sazonalidade com só 1,5 ciclo semanal).

## 5. Estrutura do projeto

```
projeto/
├── PLANO.md                    # este documento
├── RASTREABILIDADE.md          # PDF do problema + aulas <-> código, passo a passo
├── requirements.txt
├── .venv/                      # ambiente virtual (não versionar)
├── data_links/                 # symlinks para os dados brutos (não versionar)
├── data_processed/             # saídas intermediárias (não versionar — ver tabela abaixo)
├── relatorios/
│   ├── relatorio_eda.md               # checagem numérica dos problemas do PDF
│   ├── relatorio_baseline_regra.md    # Linha de base 1
│   ├── relatorio_baseline_lgbm.md     # Linha de base 2 + diagnóstico
│   ├── relatorio_etapa_b_resumo.md    # comparação das duas linhas de base
│   └── figuras/                       # fig_serie_agregada_por_hora, fig_moedas, fig_hubs, fig_normal_vs_fanout
├── notebooks/                  # exploração ad-hoc (vazio por ora)
└── src/
    ├── config.py          # caminhos centrais
    ├── patterns.py        # parser do HI-Small_Patterns.txt
    ├── eda.py              # EDA + checagem dos problemas do PDF
    ├── windowing.py        # construção de xᵢ(t) por conta (protótipo/demo, 1 conta por vez)
    ├── pipeline.py          # Etapa A: xᵢ(t) + yᵢ(t+24h) vetorizado para todas as contas elegíveis
    ├── features.py          # Etapa B.1: features de janela deslizante (Cap. 8) + split temporal
    ├── metrics.py            # recall@k, PR-AUC, antecedência média
    ├── baseline_rule.py      # Etapa B.2: Linha de base 1 (regra)
    └── baseline_lgbm.py      # Etapa B.3: Linha de base 2 (RFE + LightGBM)
```

### Como rodar

```bash
cd projeto
source .venv/bin/activate
python -m src.patterns        # parseia HI-Small_Patterns.txt -> data_processed/
python -m src.eda             # EDA completa -> relatorios/
python -m src.windowing       # demo de xi(t) para 1 conta normal + 1 fan-out -> relatorios/figuras/
python -m src.pipeline        # Etapa A: grade completa -> data_processed/grid.parquet (~1 min)
python -m src.features        # Etapa B.1: features + split -> data_processed/features.parquet (~5 min)
python -m src.baseline_rule   # Etapa B.2 -> relatorios/relatorio_baseline_regra.md
python -m src.baseline_lgbm   # Etapa B.3 -> relatorios/relatorio_baseline_lgbm.md (~1-2 min)
```

`src/pipeline.py` e `src/features.py` precisam rodar nessa ordem antes dos baselines (cada um
lê o parquet gerado pelo anterior).

## 6. Referências citadas no PDF (para o relatório final)

- ALTMAN, E. et al. *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models.*
  NeurIPS Datasets and Benchmarks, 2023.
- KOELBING, A. et al. *Modeling smurfing as a structural pattern in transaction graphs.*
  IET Blockchain, 2024.
