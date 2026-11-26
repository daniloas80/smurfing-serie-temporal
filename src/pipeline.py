"""
Etapa A — Pipeline de janelamento em escala.

Constrói, de forma vetorizada (sem laço Python por conta — `src/windowing.py`
faz isso por conta e não escala para 515 mil contas), a grade completa
x_i(t) + y_i(t+24h) para todas as contas "elegíveis" (histórico mínimo,
conforme a seção "Esparsidade" do PDF: mais de 5 transações no total).

Decisões de projeto (ligadas à Seção 4 do PDF):
- Corte da série em 10/09 23:59 (cauda artificial).
- Partição temporal estrita: treino 01-07/09, validação 08/09, teste 09-10/09.
- Histórico mínimo causal: a grade contém as contas com mais de 5 transações
  até o corte, mas cada linha (conta, t) só é usada em treino/avaliação se a
  conta já tinha mais de 5 transações ATÉ a janela t (coluna `elegivel`).
  Nenhuma decisão depende de dados posteriores a t.
- Alvos multi-horizonte y_h1..y_h4 (+6h..+24h) e o agregado y (próximas 24h).

Saída: data_processed/grid.parquet, com 1 linha por (conta, janela de 6h)
dentro do intervalo observado de cada conta, já com a coluna `y`.

Uso:
    python -m src.pipeline
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config
from .eda import load_raw

WINDOW = pd.Timedelta("6h")
PERIOD_START = pd.Timestamp("2022-09-01 00:00:00")
CUTOFF = pd.Timestamp("2022-09-10 23:59:59")
MIN_HISTORICO = 5  # contas com <= MIN_HISTORICO transações ficam de fora
HORIZON = pd.Timedelta("24h")
HORIZONS = (1, 2, 3, 4)  # passos de 6h à frente: +6h, +12h, +18h, +24h

ALL_WINDOWS = pd.date_range(PERIOD_START, CUTOFF, freq=WINDOW, inclusive="left")


def floor_to_window(ts: pd.Series) -> pd.Series:
    return PERIOD_START + ((ts - PERIOD_START) // WINDOW) * WINDOW


def eligible_accounts(df: pd.DataFrame) -> pd.Index:
    out_cnt = df["From Account"].value_counts()
    in_cnt = df["To Account"].value_counts()
    total = out_cnt.add(in_cnt, fill_value=0)
    return total[total > MIN_HISTORICO].index


def build_sparse_features(df: pd.DataFrame, accounts: pd.Index) -> pd.DataFrame:
    """Agregações por (conta, janela) só nas janelas com atividade — vetorizado."""
    out_ev = df[df["From Account"].isin(accounts)].copy()
    in_ev = df[df["To Account"].isin(accounts)].copy()
    out_ev["window_start"] = floor_to_window(out_ev["Timestamp"])
    in_ev["window_start"] = floor_to_window(in_ev["Timestamp"])

    out_agg = out_ev.groupby(["From Account", "window_start"]).agg(
        n_out=("To Account", "size"),
        volume_out=("Amount Paid", "sum"),
        n_dest_distinct=("To Account", "nunique"),
        n_moedas_out=("Payment Currency", "nunique"),
        n_ach=("Payment Format", lambda s: (s == "ACH").sum()),
    ).reset_index().rename(columns={"From Account": "account"})
    out_agg["frac_ach"] = out_agg["n_ach"] / out_agg["n_out"]
    out_agg = out_agg.drop(columns="n_ach")

    in_agg = in_ev.groupby(["To Account", "window_start"]).agg(
        n_in=("From Account", "size"),
        volume_in=("Amount Received", "sum"),
        n_moedas_in=("Receiving Currency", "nunique"),
    ).reset_index().rename(columns={"To Account": "account"})

    # destinos novos: primeira ocorrência cronológica de (conta, contraparte)
    out_sorted = out_ev.sort_values("Timestamp")
    out_sorted["is_new_dest"] = ~out_sorted.duplicated(subset=["From Account", "To Account"], keep="first")
    new_dest_agg = (out_sorted.groupby(["From Account", "window_start"])["is_new_dest"]
                     .sum().reset_index()
                     .rename(columns={"From Account": "account", "is_new_dest": "n_dest_new"}))

    # tempo médio entre transações na janela (direções combinadas)
    combined = pd.concat([
        out_ev[["From Account", "Timestamp"]].rename(columns={"From Account": "account"}),
        in_ev[["To Account", "Timestamp"]].rename(columns={"To Account": "account"}),
    ]).sort_values(["account", "Timestamp"])
    combined["diff_h"] = combined.groupby("account")["Timestamp"].diff().dt.total_seconds() / 3600
    combined["window_start"] = floor_to_window(combined["Timestamp"])
    tempo_agg = (combined.groupby(["account", "window_start"])["diff_h"].mean()
                 .reset_index().rename(columns={"diff_h": "tempo_medio_h"}))

    sparse = out_agg.merge(in_agg, on=["account", "window_start"], how="outer")
    sparse = sparse.merge(new_dest_agg, on=["account", "window_start"], how="outer")
    sparse = sparse.merge(tempo_agg, on=["account", "window_start"], how="outer")
    return sparse


def build_dense_grid(sparse: pd.DataFrame, accounts: pd.Index) -> pd.DataFrame:
    """Expande para todas as janelas do período, preenchendo inatividade com 0."""
    grid_index = pd.MultiIndex.from_product([accounts, ALL_WINDOWS], names=["account", "window_start"])
    grid = pd.DataFrame(index=grid_index).reset_index()
    grid = grid.merge(sparse, on=["account", "window_start"], how="left")

    fill_zero = ["n_out", "volume_out", "n_dest_distinct", "n_moedas_out", "frac_ach",
                 "n_in", "volume_in", "n_moedas_in", "n_dest_new"]
    grid[fill_zero] = grid[fill_zero].fillna(0)
    grid["tempo_medio_h"] = grid["tempo_medio_h"].fillna(0)
    grid["n_tx"] = (grid["n_out"] + grid["n_in"]).astype("int32")
    grid["window_end"] = grid["window_start"] + WINDOW
    return grid


def add_causal_eligibility(grid: pd.DataFrame) -> pd.DataFrame:
    """
    `elegivel` = a conta já acumulou mais de MIN_HISTORICO transações até o fim
    da janela t. Usa só o passado: a versão anterior contava transações até
    10/09 (incluindo o teste) para decidir quem entrava — vazamento.
    """
    grid = grid.sort_values(["account", "window_start"]).reset_index(drop=True)
    acumulado = grid.groupby("account", sort=False)["n_tx"].cumsum()
    grid["elegivel"] = (acumulado > MIN_HISTORICO).astype("int8")
    return grid


def build_target(grid: pd.DataFrame) -> pd.DataFrame:
    """
    Alvos multi-horizonte, passos de 6h:
      y_h{h} = 1 se a conta emite transferência FAN-OUT na janela t+h (h=1..4)
      y      = 1 se emite em qualquer das 4 janelas seguintes (próximas 24h)
    Rótulos posteriores ao CUTOFF são usados só como verdade do alvo, nunca
    como entrada.
    """
    patterns_tx = pd.read_csv(config.PROCESSED_DIR / "patterns_transactions.csv")
    fo = patterns_tx[patterns_tx["typology"] == "FAN-OUT"][["From Account", "Timestamp"]].drop_duplicates()
    fo["Timestamp"] = pd.to_datetime(fo["Timestamp"])
    ev = pd.DataFrame({"account": fo["From Account"].values,
                       "w_tx": floor_to_window(fo["Timestamp"]).values}).drop_duplicates()

    for h in HORIZONS:
        alvo = ev.assign(window_start=ev["w_tx"] - h * WINDOW)[["account", "window_start"]].drop_duplicates()
        alvo[f"y_h{h}"] = 1
        grid = grid.merge(alvo, on=["account", "window_start"], how="left")
        grid[f"y_h{h}"] = grid[f"y_h{h}"].fillna(0).astype("int8")
    grid["y"] = grid[[f"y_h{h}" for h in HORIZONS]].max(axis=1).astype("int8")
    return grid, fo


def main():
    t0 = time.time()
    print("Carregando CSV completo...")
    df = load_raw()
    df = df[df["Timestamp"] <= CUTOFF]  # corte da cauda artificial
    print(f"{len(df):,} transações após corte em {CUTOFF}.".replace(",", "."))

    accounts = eligible_accounts(df)
    print(f"{len(accounts):,} contas elegíveis (> {MIN_HISTORICO} transações) "
          f"de {df['From Account'].nunique() + df['To Account'].nunique():,} nomes de conta.".replace(",", "."))

    print("Agregando features esparsas por (conta, janela)...")
    sparse = build_sparse_features(df, accounts)
    print(f"{len(sparse):,} pares (conta, janela) com atividade.".replace(",", "."))

    print(f"Expandindo para grade densa ({len(accounts):,} contas x {len(ALL_WINDOWS)} janelas = "
          f"{len(accounts)*len(ALL_WINDOWS):,} linhas)...".replace(",", "."))
    grid = build_dense_grid(sparse, accounts)

    print("Elegibilidade causal e alvos multi-horizonte...")
    grid = add_causal_eligibility(grid)
    grid, fo = build_target(grid)
    n_pos = int(grid["y"].sum())
    eleg = grid["elegivel"] == 1
    print(f"Grade final: {len(grid):,} linhas, {n_pos} positivos "
          f"({100*n_pos/len(grid):.5f}%), {grid['account'].nunique():,} contas.".replace(",", "."))
    print(f"Linhas elegíveis (histórico > {MIN_HISTORICO} até t): {int(eleg.sum()):,}; "
          f"positivos elegíveis: {int(grid.loc[eleg, 'y'].sum())}".replace(",", "."))
    for h in HORIZONS:
        print(f"  y_h{h}: {int(grid.loc[eleg, f'y_h{h}'].sum())} positivos elegíveis")

    out_path = config.PROCESSED_DIR / "grid.parquet"
    grid.to_parquet(out_path, index=False)
    print(f"\nSalvo em {out_path} ({time.time()-t0:.1f}s no total)")


if __name__ == "__main__":
    main()
