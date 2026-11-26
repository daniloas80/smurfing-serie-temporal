# Linha de base 1 — Regra de limiar fixo (destinos novos em 24h)

Score = soma de `n_dest_new` nas últimas 4 janelas de 6h (24h). Avaliado no conjunto de teste (09–10/09). 2.112.768 linhas. 113 positivos.

**PR-AUC:** 0.1037

| k (alertas/dia) | recall@k | positivos | capturados |
|---|---|---|---|
| 10 | 0.044 | 113 | 5 |
| 20 | 0.142 | 113 | 16 |
| 50 | 0.265 | 113 | 30 |
