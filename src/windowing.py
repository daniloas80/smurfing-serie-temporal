"""
Pipeline de janelamento: constrói x_i(t), o vetor de características
agregado em janelas de 6 h por conta, conforme a Seção 2 do PDF do problema.

Reaproveita diretamente o padrão de preparação de dados em janela deslizante
usado nos notebooks das aulas (Nielsen cap. 10, função `prepared_data` /
formato NTC): cada conta vira uma sequência de vetores de características
no tempo, que mais adiante alimenta tanto o modelo tabular (LightGBM sobre
estatísticas da janela) quanto o modelo sequencial (GRU/TCN sobre a
sequência bruta de janelas).

Uso (demo com 1 conta normal x 1 conta fan-out, reproduz a Figura 1 do PDF):
    python -m src.windowing
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .eda import load_raw

WINDOW = "6h"


def account_events(df: pd.DataFrame, account: str) -> pd.DataFrame:
    """Eventos de uma conta como remetente (out) e destinatária (in), unificados."""
    out = df[df["From Account"] == account].copy()
    out["direction"] = "out"
    out["counterparty"] = out["To Account"]

    inc = df[df["To Account"] == account].copy()
    inc["direction"] = "in"
    inc["counterparty"] = inc["From Account"]

    ev = pd.concat([out, inc], ignore_index=True).sort_values("Timestamp")
    return ev


def build_account_window_features(df: pd.DataFrame, account: str,
                                   window: str = WINDOW) -> pd.DataFrame:
    """
    Constrói x_i(t) para uma única conta: um vetor por janela de `window`,
    cobrindo do primeiro ao último evento da conta no período observado.

    Colunas:
        n_out, n_in              — nº de transferências de saída/entrada
        volume_out, volume_in    — soma de Amount Paid / Amount Received (moeda nativa;
                                    conversão para USD fica para a versão completa do
                                    pipeline, que precisa de uma tabela de câmbio)
        n_dest_distinct          — nº de contrapartes distintas na janela (saída)
        n_dest_new               — nº de contrapartes nunca vistas antes de t (saída)
        n_moedas                 — nº de moedas de pagamento distintas na janela
        frac_ach                 — fração das transferências de saída em formato ACH
        tempo_medio_h            — tempo médio (h) entre transações consecutivas na janela
        is_laundering_window     — 1 se alguma transação da janela está rotulada
    """
    ev = account_events(df, account)
    if ev.empty:
        return pd.DataFrame()

    ev = ev.set_index("Timestamp")
    full_index = pd.date_range(ev.index.min().floor(window), ev.index.max().ceil(window),
                                freq=window, inclusive="left")

    rows = []
    seen_destinations: set[str] = set()
    for win_start in full_index:
        win_end = win_start + pd.Timedelta(window)
        win_ev = ev.loc[(ev.index >= win_start) & (ev.index < win_end)]
        out_ev = win_ev[win_ev["direction"] == "out"]
        in_ev = win_ev[win_ev["direction"] == "in"]

        dest_this_window = set(out_ev["counterparty"])
        new_dest = dest_this_window - seen_destinations
        seen_destinations |= dest_this_window

        times = win_ev.index.sort_values()
        if len(times) > 1:
            tempo_medio_h = pd.Series(times).diff().dt.total_seconds().dropna().mean() / 3600
        else:
            tempo_medio_h = float("nan")

        rows.append({
            "window_start": win_start,
            "n_out": len(out_ev),
            "n_in": len(in_ev),
            "volume_out": out_ev["Amount Paid"].sum(),
            "volume_in": in_ev["Amount Received"].sum(),
            "n_dest_distinct": len(dest_this_window),
            "n_dest_new": len(new_dest),
            "n_moedas": win_ev["Payment Currency"].nunique(),
            "frac_ach": (out_ev["Payment Format"] == "ACH").mean() if len(out_ev) else 0.0,
            "tempo_medio_h": tempo_medio_h,
            "is_laundering_window": int(win_ev["Is Laundering"].max() if len(win_ev) else 0),
        })

    return pd.DataFrame(rows)


def plot_comparison(feat_normal: pd.DataFrame, feat_fanout: pd.DataFrame,
                     account_normal: str, account_fanout: str) -> None:
    """Reproduz a Figura 1 do PDF: conta normal x conta em fan-out."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex="col")

    for ax, feat, title in [
        (axes[0, 0], feat_normal, f"Conta normal ({account_normal})"),
        (axes[0, 1], feat_fanout, f"Conta em fan-out ({account_fanout})"),
    ]:
        colors = feat["is_laundering_window"].map({0: "tab:blue", 1: "tab:orange"})
        ax.bar(feat["window_start"], feat["n_out"], width=0.2, color=colors)
        ax.set_title(title)
        ax.set_ylabel("Transf. de saída\n(janela 6h)")

    for ax, feat in [(axes[1, 0], feat_normal), (axes[1, 1], feat_fanout)]:
        ax.step(feat["window_start"], feat["n_dest_new"].cumsum(), where="post", color="black")
        ax.set_ylabel("Destinos distintos\n(acumulado)")
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle("Série de conta normal vs. conta em fan-out — janelas de 6h "
                 "(reprodução da Figura 1 do PDF, dados reais HI-Small)")
    fig.tight_layout()
    out_path = config.FIGURAS_DIR / "fig_normal_vs_fanout.png"
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"Figura salva em {out_path}")


def main():
    print("Carregando CSV completo...")
    df = load_raw()

    # Conta fan-out: a tentativa de 16-degree fan-out citada no Patterns.txt / PDF.
    account_fanout = "800737690"
    # Conta normal: rotina estável — atividade de saída recorrente para poucos
    # destinos fixos ao longo de quase todo o período, sem nenhuma transação
    # rotulada como lavagem (critério: 15-30 envios, 1-6 destinos distintos,
    # atividade span >= 8 dias; amostra aleatória, seed=7).
    account_normal = "813DE5E31"

    print(f"Construindo x_i(t) para a conta fan-out {account_fanout}...")
    feat_fanout = build_account_window_features(df, account_fanout)
    print(f"Construindo x_i(t) para a conta normal {account_normal}...")
    feat_normal = build_account_window_features(df, account_normal)

    feat_fanout.to_csv(config.PROCESSED_DIR / f"window_features_{account_fanout}.csv", index=False)
    feat_normal.to_csv(config.PROCESSED_DIR / f"window_features_{account_normal}.csv", index=False)

    plot_comparison(feat_normal, feat_fanout, account_normal, account_fanout)

    print("\nResumo conta fan-out:")
    print(feat_fanout[["window_start", "n_out", "n_dest_new", "n_moedas", "is_laundering_window"]]
          .loc[feat_fanout["n_dest_new"] > 0])


if __name__ == "__main__":
    main()
