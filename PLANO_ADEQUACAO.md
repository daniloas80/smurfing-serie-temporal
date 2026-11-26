# Plano de adequação ao `Trabalho_Final.pdf`

Data: 26/11/2026 · Entrega (SIGAA): **03/12/2026** · Apresentação oral: 03 ou 10/12/2026 (sorteio)

Este plano substitui a antiga "Etapa C" do `PLANO.md` (que previa só GRU e TCN). O novo documento do
professor exige um conjunto maior de modelos, um estudo de ablação de pré-processamento, análise por
horizonte e um artigo de 4 páginas.

---

## 1. Resumo do que já foi feito

| Etapa | O que foi feito | Arquivos |
|---|---|---|
| Parsing dos padrões | 370 tentativas de lavagem em 8 tipologias; 48 FAN-OUT / 43 contas de origem | `src/patterns.py` |
| EDA | 5.078.345 transações; todos os números do documento do problema conferidos (desbalanceamento 0,102%, cauda artificial, 100% ACH no fan-out…) | `src/eda.py`, `relatorios/relatorio_eda.md` |
| Protótipo de janelamento | Série xᵢ(t) para 1 conta; reprodução da Figura 1 (normal × fan-out) | `src/windowing.py` |
| Pipeline vetorizado | 264.096 contas × 40 janelas de 6h = 10,5 M linhas; alvo "fan-out nas próximas 24h"; 528 positivos (0,005%) | `src/pipeline.py` |
| Engenharia de características | 144 features (estatísticas móveis 24h/48h, lag, codificação cíclica); divisão cronológica treino 01–07/09, val 08/09, teste 09–10/09 | `src/features.py` |
| Baseline 1 (regra) | Destinos novos em 24h, ranqueados por dia — PR-AUC 0,104; recall@50 0,265 | `src/baseline_rule.py` |
| Baseline 2 (LightGBM + RFE) | PR-AUC 0,099; recall@50 0,204 — não superou a regra; diagnóstico documentado | `src/baseline_lgbm.py` |
| Documentação | `PLANO.md`, `RASTREABILIDADE.md`, deck de slides (17 slides) | — |

---

## 2. Comparação: exigências do `Trabalho_Final.pdf` × estado atual

Legenda: ✅ atendido · ⚠️ parcial / precisa ajuste · ❌ não feito

### 2.1 Formulação e caracterização temporal (peso 15%)

| Exigência | Status | O que falta |
|---|---|---|
| Contexto de aplicação real | ✅ | AML / smurfing, dataset AMLworld HI-Small |
| Relação com a dimensão temporal (causalidade, seta do tempo) | ✅ | Só redigir no artigo |
| Resolução e histórico | ✅ | 6h; 40 janelas (01–10/09); lookback 48h (8 passos) |
| Uni × multivariada, exógenas conhecidas | ✅ | Multivariada (10 variáveis); exógenas = calendário (hora/dia da semana, sin/cos) |
| Horizonte H | ⚠️ | Hoje é um alvo único (24h agregado). Precisa virar **multi-horizonte** (ver §3.4) |
| Natureza do problema | ✅ | Classificação binária |

### 2.2 Ablação de pré-processamento (peso 25%) — **principal lacuna**

| Exigência | Status | O que falta |
|---|---|---|
| ≥ 2 técnicas das categorias do PDF, COM × SEM | ❌ | As 144 features atuais são estatísticas móveis (Cap. 8) — não são decomposição nem frequência. Precisamos de duas técnicas novas |
| Protocolo anti-vazamento | ⚠️ | Ver lista abaixo |

**Problemas de vazamento encontrados no código atual:**

1. `pipeline.eligible_accounts()` escolhe as contas com > 5 transações usando dados **até 10/09**, ou seja,
   incluindo o período de teste. Correção: elegibilidade causal (contagem acumulada até a janela t) ou
   contada só no treino.
2. Não há normalização ainda (árvores não precisam), mas os modelos profundos vão precisar: z-score ajustado
   **só no treino** (como no notebook de RNN da aula).
3. As novas técnicas de decomposição devem ser **causais** (médias móveis "para trás", nunca centradas;
   perfil sazonal estimado só no treino). STL sobre a série inteira vazaria futuro.
4. O limiar para F1 / acurácia balanceada deve ser escolhido na **validação**, nunca no teste.

### 2.3 Arquiteturas (peso 25%)

| Grupo | Exigido | Status |
|---|---|---|
| A. Tabulares | Decision Tree; XGBoost **ou** Random Forest | ❌ (temos LightGBM, que não está na lista — vira extra) |
| B. Convolucionais | CNN-1D; WaveNet (dilatações 1, 2, 4, 8) | ❌ |
| C. Recorrentes | SimpleRNN; LSTM; GRU | ❌ |
| D. Híbrido | Conv1D + GRU/LSTM | ❌ |
| E. Bônus (+10%) | PatchTST / DLinear / FEDformer etc. | ❌ opcional |

### 2.4 Protocolo e métricas (peso 25%)

| Exigência | Status | O que falta |
|---|---|---|
| Divisão estritamente cronológica | ✅ | 7 / 1 / 2 dias (~70/10/20) |
| Baseline ingênuo (persistência / sazonal) | ⚠️ | A regra é um baseline de domínio; falta o **naive de persistência** (repete o último passo) e o **sazonal** (mesmo horário do dia anterior, t−4) |
| Métricas de classificação: F1, acurácia balanceada | ❌ | Adicionar |
| Comparar com **1-NN + DTW** | ❌ | Adicionar (em amostra, ver §3) |
| Métrica de domínio justificada | ✅ | PR-AUC e recall@k (já justificadas nos slides) |
| Curva do erro por horizonte (+1 … +H) | ❌ | Adicionar |
| Curvas de aprendizado (treino × validação) | ❌ | Para os modelos profundos |

### 2.5 Entregáveis (peso 10%)

| Exigência | Status | O que falta |
|---|---|---|
| Artigo de 4 páginas (Intro, Metodologia, Resultados, Link, Conclusão) | ❌ | Escrever |
| Notebooks comentados, seeds fixas, ou repositório GitHub | ⚠️ | Hoje são scripts `.py`; a pasta não é repositório git; seeds fixas só em parte |

---

## 3. Decisões de desenho propostas

### 3.1 Multi-horizonte
Horizonte H = 4 passos de 6h (6h, 12h, 18h, 24h). Alvo por passo: yₕ(t) = 1 se a conta emite transação
FAN-OUT na janela t+h. Contagem medida nos dados (pares conta × janela):

| h | treino | val | teste |
|---|---|---|---|
| +1 (6h) | 134 | 23 | 46 |
| +2 (12h) | 138 | 21 | 42 |
| +3 (18h) | 143 | 21 | 34 |
| +4 (24h) | 145 | 23 | 27 |

Dá para traçar a curva por horizonte, mas com ruído (poucos positivos no teste). O alvo agregado "algum
fan-out nas próximas 24h" (o atual) continua como alvo operacional principal da tabela geral.
Modelos profundos: saída com 4 sigmoides (como a rede multitarefa do notebook de RNN).
Árvores: um modelo por horizonte.

### 3.2 Técnicas de pré-processamento para a ablação
- **T1 — Decomposição causal (tendência / sazonalidade / resíduo):** tendência = média móvel para trás de
  24h; sazonalidade diária (período = 4 janelas) estimada só no treino; resíduo = x − tendência − sazonal.
- **T2 — Domínio da frequência:** FFT (magnitudes) sobre a janela de 48h (8 pontos) de cada variável;
  alternativa: wavelet de Haar.
- (Opcional, ligado ao bônus) **T3 — Patches** estilo PatchTST.

Ablação: cada modelo em {bruto, +T1, +T2, +T1+T2}.

### 3.3 Entrada dos modelos
- Tabulares: features da janela (as 144 atuais + as de T1/T2 quando ligadas).
- Profundos: sequência de 8 passos × 14 canais (10 variáveis + 4 de calendário), z-score do treino.
- Treino dos profundos com todos os positivos + amostra de negativos (o grid completo tem 7,4 M linhas de
  treino); avaliação sempre no teste completo (2,1 M linhas).
- 1-NN + DTW: inviável no grid completo (custo quadrático); rodar em amostra estratificada e declarar
  isso no artigo.

### 3.4 Ambiente
O venv atual é Python 3.14, sem TensorFlow disponível. Os notebooks de CNN e RNN da disciplina usam
TensorFlow/Keras → criar um venv Python 3.12 com TensorFlow + Keras + XGBoost (M3 Pro, 18 GB: suficiente
com a amostragem de negativos).

---

## 4. Próximos passos e cronograma (7 dias)

| Dia | Data | Entrega |
|---|---|---|
| 1 | 26–27/11 | **C0 — Fundação:** venv 3.12; correção da elegibilidade causal; alvos multi-horizonte; tensores de sequência; naive (persistência e sazonal); F1 / acurácia balanceada com limiar da validação; reexecutar baselines |
| 2 | 28/11 | **C1 — Ablação + tabulares:** T1 e T2 causais; Decision Tree, XGBoost (+ LightGBM como extra) em {bruto, T1, T2, T1+T2}; 1-NN + DTW em amostra |
| 3–4 | 29–30/11 | **C2 — Profundos:** CNN-1D, WaveNet, SimpleRNN, LSTM, GRU, Híbrido Conv1D+GRU; ablação; curvas de aprendizado; curva por horizonte |
| 5 | 01/12 | **C3 — Consolidação:** tabela geral, figuras, notebooks numerados com seeds, repositório GitHub |
| 6 | 02/12 | **C4 — Artigo** de 4 páginas + revisão; bônus (DLinear ou PatchTST) só se sobrar tempo |
| 7 | 03/12 | Entrega no SIGAA; adaptar os slides para a apresentação oral |

Riscos: prazo curto; positivos raros (curvas por horizonte ruidosas); custo do DTW e dos modelos profundos —
mitigado com amostragem de negativos no treino.

## 5. Decisões do autor (26/11)
TensorFlow/Keras em Python 3.12 · XGBoost · bônus DLinear · repositório público
`daniloas80/smurfing-serie-temporal` · ok para avançar até a fase C2.

## 6. Andamento (26/11)

| Fase | Status | Onde |
|---|---|---|
| C0 — ambiente 3.12, elegibilidade causal, alvos multi-horizonte, base de sequências, baselines ingênuos, F1/acurácia balanceada | ✅ | `src/pipeline.py`, `src/dataset.py`, `src/avaliacao.py` |
| C1 — T1 (decomposição causal) e T2 (FFT passa-baixa); Árvore e XGBoost nas 4 variantes; 1-NN + DTW | ✅ | `src/exp_tabulares.py`, `src/exp_dtw.py` |
| C2 — CNN-1D, WaveNet, SimpleRNN, LSTM, GRU, Híbrido, DLinear nas 4 variantes; curvas por horizonte e de aprendizado; repetição com 3 sementes extras | ✅ | `src/exp_profundos.py`, `src/consolidar.py` |
| C3 — notebooks numerados e push no GitHub | pendente | — |
| C4 — artigo de 4 páginas | pendente | — |

Resultados e discussão: `relatorios/relatorio_etapa_c.md`.

Achados que mudam a narrativa:
- A correção da elegibilidade causal removeu 79 dos 527 positivos (contas sem histórico quando o fan-out começou).
- Os modelos treinados chegam a PR-AUC 0,11–0,145, contra 0,115 da regra de domínio; no recall@50 a regra
  continua entre os melhores. Diferenças entre modelos e entre variantes ficam, na maioria, na faixa do ruído.
- Dos 102 positivos do teste, 88 são de contas **já em fan-out**; nenhum modelo captura os 14 **inícios** no
  top-50/dia. Hoje o sistema detecta a continuação do padrão, não o começo. Isso precisa entrar no artigo e
  orienta o próximo passo (ex.: alvo só de início, ou métricas separadas por grupo).
