"""
Métricas de avaliação do projeto — recall@k, PR-AUC e antecedência média —
conforme a Seção 6 do PDF do problema.

`recall@k` é a métrica principal: nº fixo de alertas por dia (a mesma
restrição de capacidade dos analistas humanos citada na dissertação do
Danilo). Isso é bem mais realista, no domínio AML, do que ROC-AUC puro,
porque o custo operacional é "quantos alertas um analista consegue revisar
por dia", não a classificação geral.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def recall_at_k_per_day(y_true: np.ndarray, y_score: np.ndarray, day: pd.Series, k: int) -> dict:
    """
    Para cada dia do período de teste, seleciona os `k` alertas de maior score
    e calcula quantos positivos reais (y_true=1) foram capturados.

    Retorna um dict com recall@k global e por dia.
    """
    df = pd.DataFrame({"y_true": y_true, "y_score": y_score, "day": day})
    total_pos = int(df["y_true"].sum())
    if total_pos == 0:
        return {"recall_at_k": float("nan"), "n_positivos": 0, "por_dia": {}}

    captured = 0
    por_dia = {}
    for d, grp in df.groupby("day"):
        top_k = grp.nlargest(k, "y_score")
        n_pos_dia = int(grp["y_true"].sum())
        n_capt_dia = int(top_k["y_true"].sum())
        captured += n_capt_dia
        por_dia[str(d)] = {
            "positivos_no_dia": n_pos_dia,
            "capturados_top_k": n_capt_dia,
            "alertas_emitidos": len(top_k),
        }

    return {
        "recall_at_k": captured / total_pos,
        "k": k,
        "n_positivos": total_pos,
        "capturados": captured,
        "por_dia": por_dia,
    }


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def lead_time_hours(df_alerts: pd.DataFrame, fan_out_events: pd.DataFrame,
                     account_col: str = "account", window_end_col: str = "window_end") -> pd.Series:
    """
    Antecedência (em horas) entre o primeiro alerta correto (y_true=1, alertado)
    de cada conta e a ÚLTIMA transferência da tentativa de fan-out daquela conta.

    `fan_out_events` precisa ter colunas [account, last_tx_time] — 1 linha por
    conta/tentativa com o timestamp da última transferência do fan-out.
    """
    alerts = df_alerts[df_alerts["alertado"] & (df_alerts["y_true"] == 1)]
    first_alert = alerts.groupby(account_col)[window_end_col].min()

    merged = fan_out_events.set_index(account_col).join(first_alert.rename("first_alert_time"), how="inner")
    merged = merged.dropna(subset=["first_alert_time"])
    lead_h = (merged["last_tx_time"] - merged["first_alert_time"]).dt.total_seconds() / 3600
    return lead_h
