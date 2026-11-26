"""
Análise exploratória do HI-Small_Trans.csv, reproduzindo e checando
numericamente os achados listados na Seção 4 (Problemas esperados nos
dados) do documento `Problema_Projeto_Final_Danilo_Silva.pdf`.

Gera:
- relatorios/figuras/fig_serie_agregada_por_hora.png  (equivalente à Figura 2 do PDF)
- relatorios/figuras/fig_moedas.png
- relatorios/figuras/fig_hubs.png
- relatorios/relatorio_eda.md  (achados numéricos comparados aos do PDF)

Uso:
    python -m src.eda
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config

CUTOFF = pd.Timestamp("2022-09-10 23:59:59")


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(
        config.TRANS_CSV,
        dtype={
            "From Bank": "category", "To Bank": "category",
            "Receiving Currency": "category", "Payment Currency": "category",
            "Payment Format": "category", "Is Laundering": "int8",
            "Amount Received": "float32", "Amount Paid": "float32",
        },
    )
    df = df.rename(columns={"Account": "From Account", "Account.1": "To Account"})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df


def section_volume_geral(df: pd.DataFrame, lines: list[str]) -> None:
    n = len(df)
    n_laund = int(df["Is Laundering"].sum())
    lines.append("## Volume geral\n")
    lines.append(f"- Transações totais: **{n:,}** (PDF: 5.078.345)".replace(",", "."))
    lines.append(f"- Transações de lavagem: **{n_laund:,}** ({100*n_laund/n:.3f}%) "
                 f"(PDF: 5.177 / 0,10%)".replace(",", "."))
    n_contas = pd.unique(pd.concat([df["From Account"], df["To Account"]])).shape[0]
    lines.append(f"- Contas únicas (origem ∪ destino): **{n_contas:,}** (PDF: 515.088)\n".replace(",", "."))


def section_cauda_artificial(df: pd.DataFrame, lines: list[str]) -> None:
    tail = df[df["Timestamp"] >= "2022-09-11"]
    n_tail = len(tail)
    pct_laund = 100 * tail["Is Laundering"].mean() if n_tail else 0
    lines.append("## Cauda artificial (11 a 18/09)\n")
    lines.append(f"- Transações de 11/09 a 18/09: **{n_tail:,}** (PDF: 1.108)".replace(",", "."))
    lines.append(f"- % de lavagem nesse trecho: **{pct_laund:.1f}%** (PDF: 59%)")
    lines.append(f"- Decisão aplicada no pipeline: cortar a série em {CUTOFF.date()} "
                 f"23:59 para evitar vazamento.\n")


def section_sazonalidade(df: pd.DataFrame, lines: list[str]) -> list:
    hourly = df.set_index("Timestamp").resample("1h").agg(
        total=("Is Laundering", "size"),
        laundering=("Is Laundering", "sum"),
    )
    pico = hourly["total"].idxmax()
    lines.append("## Sazonalidade e picos\n")
    lines.append(f"- Pico de transações: **{int(hourly['total'].max()):,}** em {pico} "
                 f"(PDF: 344 mil às 00h de 01/09)".replace(",", "."))

    dow = hourly.copy()
    dow["weekday"] = dow.index.day_of_week  # 0=Mon
    uteis = dow[dow["weekday"] < 5]["total"].mean()
    fds = dow[dow["weekday"] >= 5]["total"].mean()
    lines.append(f"- Média de transações/h em dias úteis: **{uteis:,.0f}** (PDF: ~20 mil)".replace(",", "."))
    lines.append(f"- Média de transações/h em fins de semana: **{fds:,.0f}** (PDF: ~8 mil)\n".replace(",", "."))
    return hourly


def plot_serie_agregada(hourly) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(hourly.index, hourly["total"] / 1000, color="tab:blue", linewidth=0.9)
    axes[0].set_title("Todas as transações (milhares por hora)")
    axes[0].axvspan(pd.Timestamp("2022-09-11"), hourly.index.max(),
                     color="grey", alpha=0.15, label="Cauda artificial")
    axes[0].legend(loc="upper right")

    axes[1].plot(hourly.index, hourly["laundering"], color="tab:orange", linewidth=0.9)
    axes[1].set_title("Transações de lavagem rotuladas (por hora)")
    axes[1].set_xlabel("Data")

    fig.suptitle("Série agregada por hora — HI-Small (reprodução da Figura 2 do PDF)")
    fig.tight_layout()
    fig.savefig(config.FIGURAS_DIR / "fig_serie_agregada_por_hora.png", dpi=130)
    plt.close(fig)


def section_esparsidade(df: pd.DataFrame, lines: list[str]) -> None:
    out_counts = df["From Account"].value_counts()
    in_counts = df["To Account"].value_counts()
    all_accounts = pd.unique(pd.concat([df["From Account"], df["To Account"]]))
    total_counts = out_counts.add(in_counts, fill_value=0).reindex(all_accounts, fill_value=0)
    pct_5_or_less = 100 * (total_counts <= 5).mean()
    lines.append("## Esparsidade\n")
    lines.append(f"- % de contas com ≤ 5 transações (entrada+saída): **{pct_5_or_less:.1f}%** "
                 f"(PDF: 49%)\n")


def section_moedas(df: pd.DataFrame, lines: list[str]) -> None:
    n_moedas = df["Payment Currency"].nunique()
    lines.append("## Moedas\n")
    lines.append(f"- Nº de moedas de pagamento distintas: **{n_moedas}** (PDF: 15)\n")

    counts = df["Payment Currency"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    counts.plot(kind="bar", ax=ax, color="tab:green")
    ax.set_title("Transações por moeda de pagamento")
    ax.set_ylabel("Nº de transações")
    fig.tight_layout()
    fig.savefig(config.FIGURAS_DIR / "fig_moedas.png", dpi=130)
    plt.close(fig)


def section_hubs(df: pd.DataFrame, lines: list[str]) -> None:
    out_degree = df.groupby("From Account")["To Account"].nunique()
    top = out_degree.sort_values(ascending=False).head(15)
    lines.append("## Outliers (hubs)\n")
    lines.append(f"- Maior nº de destinos distintos de uma única conta, **acumulado nos 18 dias**: "
                 f"**{int(out_degree.max())}**")
    banco_top = df[df["From Account"] == out_degree.idxmax()]["From Bank"].iloc[0]
    lines.append(f"- Conta com maior out-degree pertence ao banco **{banco_top}** "
                 f"(PDF cita o banco 070 com até 236 destinos — nossa checagem é agregada no "
                 f"período inteiro, não em janela de 6 h; refazer por janela antes de concluir "
                 f"que o número bate, isso será feito no pipeline de windowing)\n")

    fig, ax = plt.subplots(figsize=(8, 5))
    top.plot(kind="barh", ax=ax, color="tab:red")
    ax.set_xlabel("Nº de destinos distintos")
    ax.set_title("Top 15 contas por nº de destinos distintos (candidatas a hub)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(config.FIGURAS_DIR / "fig_hubs.png", dpi=130)
    plt.close(fig)


def section_formato_pagamento(df: pd.DataFrame, lines: list[str]) -> None:
    laund = df[df["Is Laundering"] == 1]
    frac_ach_all = (laund["Payment Format"] == "ACH").mean() * 100 if len(laund) else 0
    lines.append("## Artefatos do simulador\n")
    lines.append(f"- % de transações de lavagem (todas as tipologias) que usam ACH: "
                 f"**{frac_ach_all:.1f}%**")

    try:
        patterns_tx = pd.read_csv(config.PROCESSED_DIR / "patterns_transactions.csv")
        fan_out_tx = patterns_tx[patterns_tx["typology"] == "FAN-OUT"]
        frac_ach_fo = (fan_out_tx["Payment Format"] == "ACH").mean() * 100 if len(fan_out_tx) else 0
        lines.append(f"- % das {len(fan_out_tx)} transações de tentativas FAN-OUT que usam ACH: "
                     f"**{frac_ach_fo:.1f}%** (PDF: 100%)\n")
    except FileNotFoundError:
        lines.append("- (rode `python -m src.patterns` primeiro para checar o % específico de FAN-OUT)\n")


def section_rotulo_parcial(df: pd.DataFrame, tipologias_tx: int, lines: list[str]) -> None:
    n_laund = int(df["Is Laundering"].sum())
    pct = 100 * tipologias_tx / n_laund if n_laund else 0
    lines.append("## Rótulo parcial\n")
    lines.append(f"- Transações de lavagem cobertas por alguma tipologia conhecida: "
                 f"{tipologias_tx:,} / {n_laund:,} = **{pct:.1f}%** (PDF: 62%)\n".replace(",", "."))


def main():
    print("Carregando CSV completo...")
    df = load_raw()
    print(f"{len(df):,} transações carregadas.".replace(",", "."))

    lines = ["# Relatório de EDA — HI-Small_Trans.csv\n",
             "Checagem numérica dos problemas listados na Seção 4 do "
             "`Problema_Projeto_Final_Danilo_Silva.pdf`, para validar as premissas "
             "antes de construir o pipeline de janelas.\n"]

    section_volume_geral(df, lines)
    section_cauda_artificial(df, lines)
    hourly = section_sazonalidade(df, lines)
    plot_serie_agregada(hourly)
    section_esparsidade(df, lines)
    section_moedas(df, lines)
    section_hubs(df, lines)
    section_formato_pagamento(df, lines)

    try:
        patterns_tx = pd.read_csv(config.PROCESSED_DIR / "patterns_transactions.csv")
        tipologias_tx = len(patterns_tx)
    except FileNotFoundError:
        tipologias_tx = 0
    section_rotulo_parcial(df, tipologias_tx, lines)

    report_path = config.RELATORIOS_DIR / "relatorio_eda.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRelatório salvo em {report_path}")
    print(f"Figuras salvas em {config.FIGURAS_DIR}")


if __name__ == "__main__":
    main()
