"""
Classificador de base clássico 1-NN + DTW (exigido no Trabalho Final para
tarefas de classificação).

O DTW compara cada par de sequências (custo quadrático), então roda numa
amostra estratificada fixa (seed): referência = positivos da amostra de treino
+ N_REF_NEG negativos; consulta = todos os positivos do teste + N_TEST_NEG
negativos. Todos os outros modelos são reavaliados nessa mesma amostra
(src/consolidar.py) para a comparação ser justa.

DTW multivariado dependente, custo local = distância euclidiana ao quadrado,
sem restrição de banda (as sequências têm só 8 passos).

Uso:
    python -m src.exp_dtw
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score

from .avaliacao import RESULT_DIR
from .dataset import SEED, Transformador, load_base

N_REF_NEG = 3000
N_TEST_NEG = 3000


def dtw_para_referencias(q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Distância DTW de uma consulta q (T, C) para cada referência R (N, T, C)."""
    custo = ((q[None, :, None, :] - R[:, None, :, :]) ** 2).sum(-1)  # (N, T, T)
    n, T, _ = custo.shape
    D = np.full((n, T + 1, T + 1), np.inf, dtype=np.float64)
    D[:, 0, 0] = 0
    for i in range(1, T + 1):
        for j in range(1, T + 1):
            D[:, i, j] = custo[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return D[:, T, T]


def main():
    b = load_base()
    rng = np.random.default_rng(SEED)
    tf_ = Transformador(b, "bruto")

    a_tr, t_tr = b.treino
    y_tr = b.Y[a_tr, t_tr, -1]
    ref = np.concatenate([np.nonzero(y_tr == 1)[0],
                          rng.choice(np.nonzero(y_tr == 0)[0], N_REF_NEG, replace=False)])
    R = tf_.X(a_tr[ref], t_tr[ref])
    y_ref = y_tr[ref]

    at, tt = b.idx["teste"]
    y_te = b.Y[at, tt, -1]
    amostra = np.sort(np.concatenate([np.nonzero(y_te == 1)[0],
                                      rng.choice(np.nonzero(y_te == 0)[0], N_TEST_NEG, replace=False)]))
    Q = tf_.X(at[amostra], tt[amostra])
    y_q = y_te[amostra]

    t0 = time.time()
    d_pos = np.empty(len(Q))
    d_neg = np.empty(len(Q))
    for i, q in enumerate(Q):
        d = dtw_para_referencias(q, R)
        d_pos[i] = d[y_ref == 1].min()
        d_neg[i] = d[y_ref == 0].min()
    score = d_neg - d_pos
    pred = (d_pos < d_neg).astype(int)

    res = {"modelo": "1nn_dtw", "variante": "bruto",
           "n_referencia": int(len(R)), "n_consulta": int(len(Q)), "positivos_consulta": int(y_q.sum()),
           "pr_auc_amostra": float(average_precision_score(y_q, score)),
           "f1_amostra": float(f1_score(y_q, pred)),
           "acc_balanceada_amostra": float(balanced_accuracy_score(y_q, pred)),
           "segundos": round(time.time() - t0, 1)}
    np.save(RESULT_DIR / "amostra_dtw_indices.npy", amostra)
    (RESULT_DIR / "1nn_dtw__bruto.json").write_text(json.dumps(res, indent=2))
    print(res)


if __name__ == "__main__":
    main()
