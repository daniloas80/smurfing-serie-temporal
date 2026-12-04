"""
Via 3 — modelos do trabalho de PCC0108 que não estão na Etapa C.

Entrada: a mesma janela de 48h (8 passos × 14 canais, z-score do treino) do
dado bruto, achatada em 112 atributos — como a Árvore e o XGBoost da Etapa C.
Treino na mesma amostra (todos os positivos + 100 mil negativos), um modelo
por saída (ou multi-saída quando o algoritmo suporta).

  individuais  kNN, Naive Bayes, Regressão Logística, SVM linear, MLP,
               Random Forest, ExtraTrees, AdaBoost, LightGBM e
               HistGradientBoosting, com variações de hiperparâmetros como na
               Parte I-a de PCC0108. A melhor configuração de cada família é
               escolhida pela PR-AUC na VALIDAÇÃO (nunca no teste).
  bagging      comitê homogêneo (n = 5, 10, 20) da melhor configuração de kNN,
               NB, LR, SVM e MLP — os modelos que PCC0108 colocou no Bagging.
               RF, ExtraTrees, AdaBoost, LightGBM e HistGB já são comitês
               homogêneos por construção.

kNN: os 150 vizinhos de cada consulta são calculados uma vez; k = 5, 15, 50
saem da mesma lista. No Bagging, o vizinho j do conjunto bootstrap é o j-ésimo
ponto da lista global contado com sua multiplicidade na amostra — reproduz
exatamente o kNN treinado na amostra bootstrap, sem recalcular distâncias.

Uso:
    python -m src.comites.via3 individuais
    python -m src.comites.via3 bagging
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from ..dataset import ALVOS, SEED, Transformador
from .comum import RES_C, SCORES_C, Cronometro, Ctx, avaliar_c, carregar_json, sig

warnings.filterwarnings("ignore")
N_OUT = len(ALVOS)
K_MAX = 150
KS_KNN = (5, 15, 50)
TAMANHOS = (5, 10, 20)


def spw(y):
    return float((y == 0).sum() / max((y == 1).sum(), 1))


# (familia, config) -> (fábrica(seed, y_j), multi_saida)
CONFIGS = {
    "nb": {f"var={v:g}": (lambda s, y, v=v: GaussianNB(var_smoothing=v), False) for v in (1e-9, 1e-6, 1e-3)},
    "lr": {f"C={c:g}": (lambda s, y, c=c: LogisticRegression(C=c, class_weight="balanced", max_iter=1000), False)
           for c in (0.01, 0.1, 1.0)},
    "svm": {f"C={c:g}": (lambda s, y, c=c: LinearSVC(C=c, class_weight="balanced", max_iter=2000, random_state=s),
                         False) for c in (0.01, 0.1, 1.0)},
    "mlp": {f"{h}".replace(" ", ""): (lambda s, y, h=h: MLPClassifier(hidden_layer_sizes=h, max_iter=500,
                                                                      random_state=s), True)
            for h in ((10,), (50, 25), (100, 50, 25))},
    "rf": {f"n=300 folha={f}": (lambda s, y, f=f: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=f, class_weight="balanced_subsample", n_jobs=-1, random_state=s), True)
        for f in (2, 10)},
    "et": {f"n=300 folha={f}": (lambda s, y, f=f: ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=f, max_features="sqrt", class_weight="balanced_subsample",
        n_jobs=-1, random_state=s), True) for f in (2, 10)},
    "ada": {"n=200": (lambda s, y: AdaBoostClassifier(n_estimators=200, random_state=s), False)},
    "lgbm": {"n=200 d=6": (lambda s, y: LGBMClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05, scale_pos_weight=spw(y), min_child_samples=30,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        random_state=s, n_jobs=-1, verbosity=-1), False),
             "n=300 d=8": (lambda s, y: LGBMClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.03, scale_pos_weight=spw(y), min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=0.05, reg_lambda=1.0,
        random_state=s, n_jobs=-1, verbosity=-1), False)},
    "hgb": {"it=300 lr=0.05": (lambda s, y: HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, class_weight="balanced", early_stopping=False, random_state=s), False)},
}
BAGGING = ("knn", "nb", "lr", "svm", "mlp")


def _score(m, X, saida=None):
    if hasattr(m, "predict_proba"):
        p = m.predict_proba(X)
        if isinstance(p, list):            # RF/ExtraTrees multi-saída: uma matriz (n, 2) por saída
            return p[saida][:, 1]
        return p[:, saida] if saida is not None else p[:, 1]   # MLP multi-rótulo: (n, 5)
    return sig(m.decision_function(X))      # LinearSVC: margem -> (0, 1) para poder tirar média no Bagging


def ajustar(fab, multi, seed, Xtr, Ytr, Xv, Xt):
    sv = np.zeros((len(Xv), N_OUT), np.float32)
    st = np.zeros((len(Xt), N_OUT), np.float32)
    if multi:
        m = fab(seed, Ytr[:, -1]).fit(Xtr, Ytr.astype(int))
        for j in range(N_OUT):
            sv[:, j], st[:, j] = _score(m, Xv, j), _score(m, Xt, j)
    else:
        for j in range(N_OUT):
            m = fab(seed, Ytr[:, j]).fit(Xtr, Ytr[:, j].astype(int))
            sv[:, j], st[:, j] = _score(m, Xv), _score(m, Xt)
    return sv, st


def dados(ctx: Ctx):
    tf = Transformador(ctx.b, "bruto")
    f = lambda X: X.reshape(len(X), -1)
    return f(tf.X(*ctx.b.treino)), tf.Y(*ctx.b.treino), f(tf.X(ctx.av, ctx.tv)), f(tf.X(ctx.at, ctx.tt))


# ---------- kNN ----------

def vizinhos(Xtr, X, chunk=200_000):
    nn = NearestNeighbors(n_neighbors=K_MAX, n_jobs=-1).fit(Xtr)
    return np.concatenate([nn.kneighbors(X[i:i + chunk], return_distance=False).astype(np.int32)
                           for i in range(0, len(X), chunk)])


def knn_score(idx, Ytr, k, cont=None, chunk=100_000):
    """Fração de positivos entre os k vizinhos; com `cont` (multiplicidades do bootstrap), kNN da amostra bootstrap."""
    out = np.zeros((len(idx), N_OUT), np.float32)
    falta = 0
    for i in range(0, len(idx), chunk):
        I = idx[i:i + chunk]
        if cont is None:
            out[i:i + chunk] = Ytr[I[:, :k]].mean(axis=1)
            continue
        c = cont[I].astype(np.int32)
        cum = np.cumsum(c, axis=1)
        w = (np.minimum(cum, k) - np.minimum(cum - c, k)).astype(np.float32)   # quanto cada vizinho conta
        tot = w.sum(axis=1)
        falta += int((tot < k).sum())
        out[i:i + chunk] = np.einsum("rk,rkj->rj", w, Ytr[I]) / tot[:, None]
    return out, falta


def individuais(ctx: Ctx):
    Xtr, Ytr, Xv, Xt = dados(ctx)
    cr = Cronometro()
    Iv, It = vizinhos(Xtr, Xv), vizinhos(Xtr, Xt)
    np.save(SCORES_C / "knn_vizinhos_val.npy", Iv)
    np.save(SCORES_C / "knn_vizinhos_test.npy", It)
    seg_viz = cr()
    for k in KS_KNN:
        cr = Cronometro()
        sv, st = knn_score(Iv, Ytr, k)[0], knn_score(It, Ytr, k)[0]
        avaliar_c(ctx, f"v3__knn__k={k}", sv, st, {"via": "3", "grupo": "individual", "modelo": "knn",
                                                   "config": f"k={k}", "variante": "bruto", "n_modelos": 1,
                                                   "segundos": round(seg_viz + cr(), 1)})
    del Iv, It
    for fam, cfgs in CONFIGS.items():
        for nome_cfg, (fab, multi) in cfgs.items():
            cr = Cronometro()
            sv, st = ajustar(fab, multi, SEED, Xtr, Ytr, Xv, Xt)
            avaliar_c(ctx, f"v3__{fam}__{nome_cfg}", sv, st,
                      {"via": "3", "grupo": "individual", "modelo": fam, "config": nome_cfg, "variante": "bruto",
                       "n_modelos": 1, "segundos": cr()})


def melhor_config(fam: str) -> str:
    """Melhor configuração da família pela PR-AUC na validação."""
    rs = [carregar_json(f.stem) for f in RES_C.glob(f"v3__{fam}__*.json")]
    return max(rs, key=lambda r: r["pr_auc_val"])["config"]


def bagging(ctx: Ctx):
    Xtr, Ytr, Xv, Xt = dados(ctx)
    n = len(Xtr)
    for fam in BAGGING:
        cfg = melhor_config(fam)
        acc_v = np.zeros((len(Xv), N_OUT), np.float64)
        acc_t = np.zeros((len(Xt), N_OUT), np.float64)
        cr = Cronometro()
        if fam == "knn":
            k = int(cfg.split("=")[1])
            Iv = np.load(SCORES_C / "knn_vizinhos_val.npy")
            It = np.load(SCORES_C / "knn_vizinhos_test.npy")
            faltas = 0
        for i in range(max(TAMANHOS)):
            idx = np.random.default_rng(SEED * 1000 + i).integers(0, n, n)
            if fam == "knn":
                cont = np.bincount(idx, minlength=n)
                (sv, f1_), (st, f2_) = knn_score(Iv, Ytr, k, cont), knn_score(It, Ytr, k, cont)
                faltas += f1_ + f2_
            else:
                fab, multi = CONFIGS[fam][cfg]
                sv, st = ajustar(fab, multi, SEED + 1 + i, Xtr[idx], Ytr[idx], Xv, Xt)
            acc_v += sv
            acc_t += st
            if i + 1 in TAMANHOS:
                extra = {"consultas_com_menos_de_k_vizinhos": faltas} if fam == "knn" else {}
                avaliar_c(ctx, f"v3bag__{fam}__n{i + 1}", (acc_v / (i + 1)).astype(np.float32),
                          (acc_t / (i + 1)).astype(np.float32),
                          {"via": "3", "grupo": "homogeneo", "modelo": fam, "config": cfg, "variante": "bruto",
                           "metodo": "bagging", "n_modelos": i + 1, "segundos": cr(), **extra})


if __name__ == "__main__":
    ctx = Ctx()
    {"individuais": individuais, "bagging": bagging}[sys.argv[1]](ctx)
