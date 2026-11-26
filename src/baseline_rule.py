"""
Etapa B (parte 2) — Linha de base 1: regra de limiar fixo.

"Alerta se o nº de destinos novos em 24h passar de um limiar fixo" — a
mesma lógica dos sistemas AML atuais citados no PDF (Seção 6), que geram
>95% de falsos positivos por regras de valor/contagem fixas. Serve de piso
de comparação: qualquer modelo (Etapa B.2 em diante) só se justifica se
superar esta regra simples em recall@k.

Uso:
    python -m src.baseline_rule
"""
from __future__ import annotations

import pandas as pd

from . import config
from .metrics import pr_auc, recall_at_k_per_day

K_ALERTAS_POR_DIA = [10, 20, 50]


def main():
    grid = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet")
    grid = grid.sort_values(["account", "window_start"]).reset_index(drop=True)

    # score da regra: soma de destinos novos nas últimas 4 janelas (24h)
    grid["score_regra"] = (
        grid.groupby("account", sort=False)["n_dest_new"]
        .rolling(4, min_periods=1).sum()
        .reset_index(level=0, drop=True)
    )

    teste = grid[grid["window_start"] >= "2022-09-09"].copy()
    teste["dia"] = teste["window_start"].dt.date

    lines = ["# Linha de base 1 — Regra de limiar fixo (destinos novos em 24h)\n"]
    lines.append(f"Score = soma de `n_dest_new` nas últimas 4 janelas de 6h (24h). "
                 f"Avaliado no conjunto de teste (09–10/09), {len(teste):,} linhas, "
                 f"{int(teste['y'].sum())} positivos.\n".replace(",", "."))

    auc = pr_auc(teste["y"].to_numpy(), teste["score_regra"].to_numpy())
    lines.append(f"**PR-AUC:** {auc:.4f}\n")

    lines.append("| k (alertas/dia) | recall@k | positivos | capturados |")
    lines.append("|---|---|---|---|")
    for k in K_ALERTAS_POR_DIA:
        res = recall_at_k_per_day(teste["y"].to_numpy(), teste["score_regra"].to_numpy(), teste["dia"], k)
        lines.append(f"| {k} | {res['recall_at_k']:.3f} | {res['n_positivos']} | {res['capturados']} |")

    report_path = config.RELATORIOS_DIR / "relatorio_baseline_regra.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nRelatório salvo em {report_path}")


if __name__ == "__main__":
    main()
