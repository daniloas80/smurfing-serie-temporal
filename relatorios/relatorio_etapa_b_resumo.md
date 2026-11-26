# Resumo — Etapa B: Linhas de base

Comparação das duas linhas de base no conjunto de teste (09–10/09), 2.112.768
janelas (conta × 6h), 113 positivos (janelas de conta que emitem uma
transferência de tentativa FAN-OUT nas 24h seguintes).

| Modelo | PR-AUC | recall@10 | recall@20 | recall@50 |
|---|---|---|---|---|
| **Baseline 1 — regra** (soma de destinos novos em 24h) | **0,1037** | 0,044 | **0,142** | **0,265** |
| **Baseline 2 — LightGBM + RFE** (20 de 144 features, Cap. 8/9) | 0,0987 | **0,053** | 0,115 | 0,204 |

**Leitura honesta:** a regra simples de um único indicador (nº de destinos
novos acumulado em 24h) iguala ou supera o modelo multivariado em quase todos
os pontos de operação. Isso é esperado dado o tamanho da amostra positiva
(366 no treino, 113 no teste) frente ao espaço de features (144 candidatas),
e está discutido em detalhe em `relatorio_baseline_lgbm.md` (seção
"Diagnóstico"). O achado reforça a hipótese do PDF de que um modelo
*sequencial* (Etapa C), que processa a série bruta em vez de um vetor de
estatísticas agregadas, é o próximo passo natural — não um ajuste fino do
LightGBM.

## Arquivos desta etapa

- `data_processed/grid.parquet` — grade x_i(t) + y_i(t+24h), 264.096 contas × 40 janelas.
- `data_processed/features.parquet` — grade + 144 features derivadas (Cap. 8) + split temporal.
- `relatorio_baseline_regra.md` — Linha de base 1.
- `relatorio_baseline_lgbm.md` — Linha de base 2, com a lista de features selecionadas pelo RFE,
  importância no modelo final e o diagnóstico completo.
