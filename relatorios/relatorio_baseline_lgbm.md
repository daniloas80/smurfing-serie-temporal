# Linha de base 2 — LightGBM com seleção de features via RFE

Treino: 7.394.688 linhas (366 positivos esperados). Validação: 1.056.384. Teste: 2.112.768.

## Seleção de características (RFE, Cap. 9)

20 de 144 features candidatas (Cap. 8), selecionadas com `RandomForestClassifier` + `sklearn.feature_selection.RFE` sobre amostra balanceada (todos os positivos + até 100x negativos por positivo):

`frac_ach_sum24h`, `volume_out_mean24h`, `frac_ach_mean24h`, `volume_out_std24h`, `frac_ach_std24h`, `volume_out_max24h`, `frac_ach_max24h`, `frac_ach_sum48h`, `tempo_medio_h_sum48h`, `volume_out_mean48h`, `volume_in_mean48h`, `frac_ach_mean48h`, `tempo_medio_h_mean48h`, `volume_in_std48h`, `frac_ach_std48h`, `volume_out_max48h`, `volume_in_max48h`, `n_moedas_out_max48h`, `frac_ach_max48h`, `tempo_medio_h_max48h`

## Importância das features no LightGBM final

| feature | importância |
|---|---|
| `frac_ach_sum48h` | 128 |
| `frac_ach_std48h` | 74 |
| `frac_ach_sum24h` | 60 |
| `n_moedas_out_max48h` | 54 |
| `tempo_medio_h_sum48h` | 52 |
| `frac_ach_mean48h` | 37 |
| `tempo_medio_h_mean48h` | 36 |
| `frac_ach_max48h` | 32 |
| `volume_in_max48h` | 25 |
| `tempo_medio_h_max48h` | 19 |
| `frac_ach_std24h` | 17 |
| `frac_ach_max24h` | 11 |
| `volume_in_std48h` | 9 |
| `volume_out_max48h` | 7 |
| `frac_ach_mean24h` | 7 |
| `volume_in_mean48h` | 4 |
| `volume_out_mean24h` | 3 |
| `volume_out_max24h` | 3 |
| `volume_out_mean48h` | 0 |
| `volume_out_std24h` | 0 |

## Resultado no conjunto de teste (09–10/09)

**PR-AUC:** 0.0987

| k (alertas/dia) | recall@k | positivos | capturados |
|---|---|---|---|
| 10 | 0.053 | 113 | 6 |
| 20 | 0.115 | 113 | 13 |
| 50 | 0.204 | 113 | 23 |

## Diagnóstico: por que o LightGBM não supera a regra simples

A Linha de base 1 (regra: soma de destinos novos em 24h) tem PR-AUC 0,1037 e recall@50 de 0,265 no mesmo conjunto de teste (`relatorio_baseline_regra.md`) — ligeiramente acima do LightGBM aqui treinado. Isso não é o resultado esperado em primeira leitura, mas é explicável e vale registrar como achado desta etapa, não escondido:

1. **Poucos positivos para o espaço de features.** O treino tem apenas 366 janelas positivas contra 144 features candidatas (Cap. 8). Mesmo após o RFE reduzir para 20, um modelo multivariado tem muito mais graus de liberdade do que exemplos positivos para ajustá-los — risco de overfitting alto, típico de eventos raros.
2. **Saturação do score com `scale_pos_weight` alto.** Com `scale_pos_weight = n_neg/n_pos ≈ 20.000` (o valor 'correto' pela proporção de classes) e árvores profundas, o modelo colapsa os scores em poucos valores extremos (muitas linhas empatadas em ~0 ou ~1), o que zera o recall@k por desempate arbitrário no ranking — corrigido aqui usando um peso moderado (50) e um modelo raso, mas o efeito mostra como essa é uma armadilha real do domínio AML, não só deste experimento.
3. **O próprio RFE não elegeu `n_dest_new`** (a feature que sustenta a hipótese do PDF e a Linha de base 1) nas rodadas testadas — ele prefere estatísticas agregadas de volume e `frac_ach`. É um sinal de que a seleção automática, com tão poucos positivos, pode não reconhecer a feature com significado de domínio mais forte.

**Implicação para a Etapa C (modelo sequencial):** a hipótese do PDF é que a *sequência* bruta de janelas (não um vetor de estatísticas agregadas) carregue o sinal — é exatamente o que GRU/TCN processam nativamente, com pesos compartilhados entre passos de tempo em vez de uma feature por estatística. Isso pode lidar melhor com a escassez de positivos do que o LightGBM tabular, e é a próxima coisa a testar.

