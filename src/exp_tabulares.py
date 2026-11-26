"""
Grupo A (tabulares com janelamento/lags) + baselines ingênuos.

Baselines (sem treino, só o sinal n_dest_new):
  naive_persistencia — repete o último passo: n_dest_new(t)
  naive_sazonal      — mesmo horário do dia anterior: n_dest_new(t-4)
  regra_24h          — soma de n_dest_new em t-3..t (a regra do domínio)
Modelos (um por alvo, entrada = janela de 8 passos achatada):
  arvore_decisao, xgboost — em cada variante de pré-processamento.

Uso:
    python -m src.exp_tabulares
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .avaliacao import avaliar
from .dataset import ALVOS, I_DEST_NEW, SEED, VARIANTES, Transformador, load_base


def baselines_ingenuos(b):
    D = b.V[..., I_DEST_NEW]
    D_pad = np.concatenate([np.zeros((D.shape[0], 4), D.dtype), D], axis=1)
    sinais = {
        "naive_persistencia": lambda a, t: D[a, t],
        "naive_sazonal": lambda a, t: D_pad[a, t],              # t-4 (deslocado pelo pad)
        "regra_24h": lambda a, t: D_pad[a, t + 1] + D_pad[a, t + 2] + D_pad[a, t + 3] + D_pad[a, t + 4],
    }
    av, tv = b.idx["validacao"]
    at, tt = b.idx["teste"]
    for nome, f in sinais.items():
        s_val = np.repeat(f(av, tv)[:, None], len(ALVOS), axis=1).astype(np.float32)
        s_test = np.repeat(f(at, tt)[:, None], len(ALVOS), axis=1).astype(np.float32)
        avaliar(nome, "bruto", s_val, b.Y[av, tv], s_test, b.Y[at, tt], tt)


def modelos(seed: int = SEED):
    return {
        "arvore_decisao": lambda: DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                                         class_weight="balanced", random_state=seed),
        "xgboost": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                         colsample_bytree=0.8, scale_pos_weight=10, tree_method="hist",
                                         n_jobs=-1, random_state=seed),
    }


def score(m, X):
    if isinstance(m, XGBClassifier):
        return m.predict(X, output_margin=True)
    return m.predict_proba(X)[:, 1]


def main(variantes=VARIANTES, seeds=(SEED,), so=None):
    b = load_base()
    if seeds == (SEED,):
        baselines_ingenuos(b)
    av, tv = b.idx["validacao"]
    at, tt = b.idx["teste"]
    for variante in variantes:
        t0 = time.time()
        tf = Transformador(b, variante)
        Xtr = tf.X(*b.treino).reshape(len(b.treino[0]), -1)
        Ytr = tf.Y(*b.treino)
        Xv = tf.X(av, tv).reshape(len(av), -1)
        Xt = tf.X(at, tt).reshape(len(at), -1)
        execucoes = [(n, f, s) for s in seeds for n, f in modelos(s).items() if so is None or n in so]
        for nome, fabrica, seed in execucoes:
            rotulo = variante if seed == SEED else f"{variante}_s{seed}"
            s_val = np.zeros((len(av), len(ALVOS)), np.float32)
            s_test = np.zeros((len(at), len(ALVOS)), np.float32)
            for j in range(len(ALVOS)):
                m = fabrica().fit(Xtr, Ytr[:, j])
                s_val[:, j] = score(m, Xv)
                s_test[:, j] = score(m, Xt)
            avaliar(nome, rotulo, s_val, b.Y[av, tv], s_test, b.Y[at, tt], tt,
                    extra={"n_features": Xtr.shape[1], "seed": seed})
        del Xv, Xt
        print(f"  variante {variante} em {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    # python -m src.exp_tabulares --sementes 1,2,3   -> repete o XGBoost (dado bruto) com outras sementes
    import sys
    args = sys.argv[1:]
    if args[:1] == ["--sementes"]:
        main(variantes=("bruto",), seeds=tuple(int(s) for s in args[1].split(",")), so={"xgboost"})
    else:
        main()
