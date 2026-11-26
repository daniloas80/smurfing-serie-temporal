"""
Etapa B (parte 1) — Features para a Linha de base 2 (tabular).

Transforma a grade x_i(t) (uma linha por conta/janela) em um vetor de
características com memória de w=48h (8 janelas de 6h), conforme a
hipótese do PDF: "a informação presente em x_i(t-w:t), com w=48h, permite
estimar y_i(t+h)".

Reaproveita diretamente o Capítulo 8 das aulas (Gerando e Selecionando
Características para Séries Temporais): em vez de alimentar o modelo com a
série bruta, geramos um catálogo de estatísticas descritivas por janela
deslizante — soma, média, desvio, assimetria (skew) e curtose — exatamente
o "Catálogo de Características & Estatísticas Descritivas" da Seção 3
daquele notebook. A codificação cíclica de hora-do-dia/dia-da-semana
(sen/cos) é o equivalente simplificado, sem FFT, do que a Seção 4 do mesmo
notebook (periodogramas) trata em profundidade — registrado como extensão
possível no PLANO.md.

Uso:
    python -m src.features
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .pipeline import ALL_WINDOWS

LOOKBACK_WINDOWS = (4, 8)  # 24h e 48h — o w=48h é a hipótese central do PDF,
                            # mas 24h (a janela usada pela própria Linha de
                            # base 1) entra também para não jogar fora o sinal
                            # mais forte já comprovado pela regra.

RAW_COLS = ["n_out", "n_in", "volume_out", "volume_in", "n_dest_distinct",
            "n_dest_new", "n_moedas_out", "n_moedas_in", "frac_ach", "tempo_medio_h"]

# Partição temporal estrita definida no PDF (Seção 4, linha "Janela curta")
TRAIN_END = pd.Timestamp("2022-09-07 23:59:59")
VAL_END = pd.Timestamp("2022-09-08 23:59:59")


def assign_split(window_start: pd.Series) -> pd.Series:
    return pd.cut(
        window_start,
        bins=[pd.Timestamp.min, TRAIN_END, VAL_END, pd.Timestamp.max],
        labels=["treino", "validacao", "teste"],
    )


def add_cyclical_time_features(grid: pd.DataFrame) -> pd.DataFrame:
    hour = grid["window_start"].dt.hour
    dow = grid["window_start"].dt.day_of_week
    grid["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    grid["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    grid["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    grid["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return grid


def add_rolling_features(grid: pd.DataFrame) -> pd.DataFrame:
    """
    Estatísticas de janela deslizante causal (até a própria janela t,
    inclusive) sobre os últimos N registros de cada conta, para cada N em
    LOOKBACK_WINDOWS (24h e 48h). `grid` precisa estar ordenado por
    (account, window_start).
    """
    g = grid.groupby("account", sort=False)

    all_feats = [grid.reset_index(drop=True)]
    for n_windows in LOOKBACK_WINDOWS:
        label = f"{n_windows * 6}h"
        roll = g[RAW_COLS].rolling(n_windows, min_periods=1)
        for stat_name, fn in [("sum", "sum"), ("mean", "mean"), ("std", "std"),
                               ("skew", "skew"), ("kurt", "kurt"), ("max", "max")]:
            stat_df = getattr(roll, fn)()
            stat_df = stat_df.reset_index(level=0, drop=True)
            stat_df.columns = [f"{c}_{stat_name}{label}" for c in RAW_COLS]
            all_feats.append(stat_df.reset_index(drop=True))

    # lag de 1 janela (6h atrás) — contraste "agora vs. janela anterior"
    lag1 = g[RAW_COLS].shift(1)
    lag1.columns = [f"{c}_lag1" for c in RAW_COLS]
    all_feats.append(lag1.reset_index(drop=True))

    return pd.concat(all_feats, axis=1)


def build_feature_table() -> pd.DataFrame:
    grid = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet")
    grid = grid.sort_values(["account", "window_start"]).reset_index(drop=True)
    grid = add_cyclical_time_features(grid)
    grid = add_rolling_features(grid)
    grid["split"] = assign_split(grid["window_start"])
    return grid


def main():
    print("Construindo tabela de features (rolling 48h)...")
    feat = build_feature_table()
    print(f"{len(feat):,} linhas, {feat.shape[1]} colunas.".replace(",", "."))
    print(feat["split"].value_counts())
    print(f"Positivos por split:\n{feat.groupby('split', observed=True)['y'].sum()}")

    out_path = config.PROCESSED_DIR / "features.parquet"
    feat.to_parquet(out_path, index=False)
    print(f"\nSalvo em {out_path}")


if __name__ == "__main__":
    main()
