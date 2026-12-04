"""
Via 2 — comitês com os modelos do próprio trabalho.

  base     re-treina os 9 modelos (Árvore, XGBoost, CNN-1D, WaveNet, SimpleRNN,
           LSTM, GRU, Híbrido, DLinear) nas 4 variantes, com as MESMAS funções,
           hiperparâmetros e semente da Etapa C, gravando agora também os scores
           de validação. Confere a reprodução contra os scores de teste salvos.
  bagging  comitê homogêneo de cada modelo (dado bruto): n membros, cada um
           treinado numa amostra bootstrap (com reposição, mesmo tamanho) da
           amostra de treino e com semente própria — o BaggingClassifier do
           trabalho de PCC0108. Agregação: média das probabilidades. Avaliado
           em n = 5, 10 e 20 (os 5 primeiros membros fazem parte do comitê de 10…).

Uso:
    python -m src.comites.via2 base
    python -m src.comites.via2 bagging
"""
from __future__ import annotations

import sys

import numpy as np
from sklearn.metrics import average_precision_score

from ..avaliacao import SCORES_DIR
from ..dataset import ALVOS, SEED, VARIANTES, Transformador
from ..exp_tabulares import modelos as modelos_tab, score as score_tab
from .comum import J, Cronometro, Ctx, avaliar_c, verificar_equivalencia

TAB = ["arvore_decisao", "xgboost"]
PROF = ["cnn1d", "wavenet", "simple_rnn", "lstm", "gru", "hibrido_conv_gru", "dlinear"]
BASE = TAB + PROF
TAMANHOS = (5, 10, 20)


def treinar(nome, Xtr, Ytr, Xmon, Ymon, Xv, Xt, seed):
    """Mesmo treino da Etapa C (exp_tabulares / exp_profundos); devolve scores brutos."""
    n_out = len(ALVOS)
    if nome in TAB:
        fab = modelos_tab(seed)[nome]
        f = lambda X: X.reshape(len(X), -1)
        sv = np.zeros((len(Xv), n_out), np.float32)
        st = np.zeros((len(Xt), n_out), np.float32)
        for j in range(n_out):
            m = fab().fit(f(Xtr), Ytr[:, j])
            sv[:, j], st[:, j] = score_tab(m, f(Xv)), score_tab(m, f(Xt))
        return sv, st, {}
    import keras
    from ..exp_profundos import BATCH, EPOCHS, MODELOS, perda
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    m = MODELOS[nome](Xtr.shape[1:])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss=perda)
    h = m.fit(Xtr, Ytr, validation_data=(Xmon, Ymon), epochs=EPOCHS, batch_size=BATCH, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
    sv = m.predict(Xv, batch_size=8192, verbose=0)
    st = m.predict(Xt, batch_size=8192, verbose=0)
    return sv, st, {"epocas": len(h.history["loss"])}


def prob(nome: str, s: np.ndarray) -> np.ndarray:
    """Probabilidade a partir do score bruto: a árvore já devolve probabilidade; XGBoost (margem) e redes (logit) não."""
    from .comum import sig
    return s.astype(np.float32) if nome == "arvore_decisao" else sig(s)


def dados(ctx: Ctx, variante: str):
    tf = Transformador(ctx.b, variante)
    return (tf.X(*ctx.b.treino), tf.Y(*ctx.b.treino), tf.X(*ctx.b.val_mon), tf.Y(*ctx.b.val_mon),
            tf.X(ctx.av, ctx.tv), tf.X(ctx.at, ctx.tt))


def base(ctx: Ctx):
    for variante in VARIANTES:
        Xtr, Ytr, Xmon, Ymon, Xv, Xt = dados(ctx, variante)
        for nome in BASE:
            cr = Cronometro()
            sv, st, extra = treinar(nome, Xtr, Ytr, Xmon, Ymon, Xv, Xt, SEED)
            seg = cr()
            orig = np.load(SCORES_DIR / f"{nome}__{variante}.npy")[:, J]
            extra["reproducao"] = {"corr_teste_etapa_c": float(np.corrcoef(orig, st[:, J])[0, 1]),
                                   "pr_auc_etapa_c": float(average_precision_score(ctx.yt[:, J], orig))}
            avaliar_c(ctx, f"v2__{nome}__{variante}", sv, st,
                      {"via": "2", "grupo": "individual", "modelo": nome, "variante": variante,
                       "n_modelos": 1, "segundos": seg, **extra})
        del Xv, Xt


def bagging(ctx: Ctx):
    Xtr, Ytr, Xmon, Ymon, Xv, Xt = dados(ctx, "bruto")
    n = len(Xtr)
    for nome in BASE:
        acc_v = np.zeros((len(Xv), len(ALVOS)), np.float64)
        acc_t = np.zeros((len(Xt), len(ALVOS)), np.float64)
        cr = Cronometro()
        for i in range(max(TAMANHOS)):
            idx = np.random.default_rng(SEED * 1000 + i).integers(0, n, n)
            sv, st, _ = treinar(nome, Xtr[idx], Ytr[idx], Xmon, Ymon, Xv, Xt, SEED + 1 + i)
            acc_v += prob(nome, sv)
            acc_t += prob(nome, st)
            if i + 1 in TAMANHOS:
                avaliar_c(ctx, f"v2bag__{nome}__n{i + 1}", (acc_v / (i + 1)).astype(np.float32),
                          (acc_t / (i + 1)).astype(np.float32),
                          {"via": "2", "grupo": "homogeneo", "modelo": nome, "variante": "bruto",
                           "metodo": "bagging", "n_modelos": i + 1, "segundos": cr()})


if __name__ == "__main__":
    ctx = Ctx()
    verificar_equivalencia(ctx)
    {"base": base, "bagging": bagging}[sys.argv[1]](ctx)
