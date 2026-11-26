"""
Avaliação comum a todos os modelos.

Para cada execução (modelo × variante) recebe os scores de validação e teste
das 5 saídas [y_h1..y_h4, y] e calcula:
  - alvo principal y (próximas 24h): PR-AUC, recall@k por dia (k=10,20,50),
    F1 e acurácia balanceada no limiar que maximiza o F1 NA VALIDAÇÃO
  - por horizonte h=1..4: PR-AUC e recall@50 (curva de evolução do erro)
Os scores de teste ficam salvos para comparações posteriores (amostra do DTW).
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, precision_recall_curve

from . import config
from .dataset import ALVOS, dia_do_teste
from .metrics import recall_at_k_per_day

RESULT_DIR = config.RELATORIOS_DIR.parent / "resultados"
SCORES_DIR = config.PROCESSED_DIR / "scores"
KS = (10, 20, 50)


def limiar_f1(y: np.ndarray, s: np.ndarray) -> float:
    p, r, thr = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thr[np.argmax(f1)])


def avaliar(nome: str, variante: str, s_val: np.ndarray, y_val: np.ndarray,
            s_test: np.ndarray, y_test: np.ndarray, t_test: np.ndarray, extra: dict | None = None) -> dict:
    RESULT_DIR.mkdir(exist_ok=True)
    SCORES_DIR.mkdir(exist_ok=True)
    dia = dia_do_teste(t_test)
    j = len(ALVOS) - 1
    thr = limiar_f1(y_val[:, j], s_val[:, j])
    pred = s_test[:, j] >= thr
    res = {
        "modelo": nome, "variante": variante,
        "pr_auc": float(average_precision_score(y_test[:, j], s_test[:, j])),
        "f1": float(f1_score(y_test[:, j], pred, zero_division=0)),
        "acc_balanceada": float(balanced_accuracy_score(y_test[:, j], pred)),
        "limiar_val": thr, "alertas_no_limiar": int(pred.sum()),
    }
    for k in KS:
        res[f"recall@{k}"] = recall_at_k_per_day(y_test[:, j], s_test[:, j], dia, k)["recall_at_k"]
    res["horizonte"] = {}
    for i, alvo in enumerate(ALVOS[:-1]):
        res["horizonte"][alvo] = {
            "pr_auc": float(average_precision_score(y_test[:, i], s_test[:, i])),
            "recall@50": recall_at_k_per_day(y_test[:, i], s_test[:, i], dia, 50)["recall_at_k"],
        }
    if extra:
        res.update(extra)
    tag = f"{nome}__{variante}"
    (RESULT_DIR / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    np.save(SCORES_DIR / f"{tag}.npy", s_test.astype(np.float32))
    print(f"[{tag}] PR-AUC={res['pr_auc']:.4f} R@10={res['recall@10']:.3f} R@20={res['recall@20']:.3f} "
          f"R@50={res['recall@50']:.3f} F1={res['f1']:.3f} AccBal={res['acc_balanceada']:.3f}", flush=True)
    return res
