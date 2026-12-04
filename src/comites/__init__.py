"""
Experimento adicional: comitês de classificadores (homogêneos e heterogêneos).

Adapta para séries temporais a lógica do trabalho da disciplina PCC0108
(Aprendizagem de Máquina): Bagging com n = 5, 10, 20; votação soft, hard e
ponderada sobre os melhores modelos; stacking com meta-classificador.

Nada deste pacote altera os arquivos da Etapa C: lê `data_processed/base.npz`
e `resultados/*.json`, e escreve só em `resultados_comites/`,
`data_processed/scores_comites/` e `relatorios/relatorio_comites.md`.
"""
