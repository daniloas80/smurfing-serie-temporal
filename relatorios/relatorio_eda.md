# Relatório de EDA — HI-Small_Trans.csv

Checagem numérica dos problemas listados na Seção 4 do `Problema_Projeto_Final_Danilo_Silva.pdf`, para validar as premissas antes de construir o pipeline de janelas.

## Volume geral

- Transações totais: **5.078.345** (PDF: 5.078.345)
- Transações de lavagem: **5.177** (0.102%) (PDF: 5.177 / 0.10%)
- Contas únicas (origem ∪ destino): **515.080** (PDF: 515.088)

## Cauda artificial (11 a 18/09)

- Transações de 11/09 a 18/09: **1.108** (PDF: 1.108)
- % de lavagem nesse trecho: **59.1%** (PDF: 59%)
- Decisão aplicada no pipeline: cortar a série em 2022-09-10 23:59 para evitar vazamento.

## Sazonalidade e picos

- Pico de transações: **344.208** em 2022-09-01 00:00:00 (PDF: 344 mil às 00h de 01/09)
- Média de transações/h em dias úteis: **15.468** (PDF: ~20 mil)
- Média de transações/h em fins de semana: **4.552** (PDF: ~8 mil)

## Esparsidade

- % de contas com ≤ 5 transações (entrada+saída): **48.7%** (PDF: 49%)

## Moedas

- Nº de moedas de pagamento distintas: **15** (PDF: 15)

## Outliers (hubs)

- Maior nº de destinos distintos de uma única conta, **acumulado nos 18 dias**: **14230**
- Conta com maior out-degree pertence ao banco **70** (PDF cita o banco 070 com até 236 destinos — nossa checagem é agregada no período inteiro, não em janela de 6 h; refazer por janela antes de concluir que o número bate, isso será feito no pipeline de windowing)

## Artefatos do simulador

- % de transações de lavagem (todas as tipologias) que usam ACH: **86.6%**
- % das 342 transações de tentativas FAN-OUT que usam ACH: **100.0%** (PDF: 100%)

## Rótulo parcial

- Transações de lavagem cobertas por alguma tipologia conhecida: 3.209 / 5.177 = **62.0%** (PDF: 62%)
