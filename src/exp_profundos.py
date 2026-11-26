"""
Grupos B, C, D (+ bônus E) — modelos profundos em Keras/TensorFlow.

Entrada: sequência (8 passos de 6h, C canais) já normalizada com z-score do
treino. Saída: 5 logits [y_h1..y_h4, y] — uma rede multitarefa, como a
"Dense com várias unidades de saída" do notebook de RNN da disciplina.

Perda: entropia cruzada ponderada (positivos com peso POS_WEIGHT), porque a
amostra de treino tem ~1 positivo para cada 330 negativos.

Uso:
    python -m src.exp_profundos                 # todos os modelos e variantes
    python -m src.exp_profundos gru lstm        # só alguns modelos
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import tensorflow as tf
import keras
from keras import layers

from .avaliacao import RESULT_DIR, avaliar
from .dataset import ALVOS, SEED, VARIANTES, Transformador, load_base

POS_WEIGHT = 30.0
EPOCHS = 30
BATCH = 256
UNITS = 32
N_OUT = len(ALVOS)


def perda(y, logits):
    return tf.reduce_mean(tf.nn.weighted_cross_entropy_with_logits(labels=y, logits=logits, pos_weight=POS_WEIGHT))


def cnn1d(shape):
    x_in = keras.Input(shape)
    x = layers.Conv1D(UNITS, 3, padding="causal", activation="relu")(x_in)
    x = layers.Conv1D(UNITS, 3, padding="causal", activation="relu")(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.2)(layers.Dense(UNITS, activation="relu")(x))
    return keras.Model(x_in, layers.Dense(N_OUT)(x))


def wavenet(shape):
    """Convoluções causais dilatadas d=1,2,4 com ativação com portão; campo receptivo = 8 passos."""
    x_in = keras.Input(shape)
    x = layers.Conv1D(UNITS, 1)(x_in)
    skips = []
    for d in (1, 2, 4):
        f = layers.Conv1D(UNITS, 2, dilation_rate=d, padding="causal", activation="tanh")(x)
        g = layers.Conv1D(UNITS, 2, dilation_rate=d, padding="causal", activation="sigmoid")(x)
        z = layers.Conv1D(UNITS, 1)(layers.Multiply()([f, g]))
        skips.append(z)
        x = layers.Add()([x, z])
    s = layers.Activation("relu")(layers.Add()(skips))
    s = layers.Lambda(lambda t: t[:, -1, :])(s)
    s = layers.Dense(UNITS, activation="relu")(s)
    return keras.Model(x_in, layers.Dense(N_OUT)(s))


def recorrente(celula):
    def f(shape):
        x_in = keras.Input(shape)
        x = celula(UNITS)(x_in)
        return keras.Model(x_in, layers.Dense(N_OUT)(x))
    return f


def hibrido(shape):
    """Conv1D como extrator local e subamostrador temporal, seguido de GRU."""
    x_in = keras.Input(shape)
    x = layers.Conv1D(UNITS, 3, padding="causal", activation="relu")(x_in)
    x = layers.MaxPooling1D(2)(x)
    x = layers.GRU(UNITS)(x)
    return keras.Model(x_in, layers.Dense(N_OUT)(x))


def dlinear(shape):
    """
    DLinear (Zeng et al., 2023) adaptado para classificação: decompõe a janela
    de entrada em tendência (média móvel) + restante, aplica uma camada linear
    sobre o eixo do tempo em cada parte e projeta para os 5 alvos.
    """
    x_in = keras.Input(shape)
    tend = layers.AveragePooling1D(3, strides=1, padding="same")(x_in)
    rest = layers.Subtract()([x_in, tend])
    perm = layers.Permute((2, 1))
    z = layers.Add()([layers.Dense(4)(perm(tend)), layers.Dense(4)(perm(rest))])  # (C, 4)
    return keras.Model(x_in, layers.Dense(N_OUT)(layers.Flatten()(z)))


MODELOS = {
    "cnn1d": cnn1d,
    "wavenet": wavenet,
    "simple_rnn": recorrente(layers.SimpleRNN),
    "lstm": recorrente(layers.LSTM),
    "gru": recorrente(layers.GRU),
    "hibrido_conv_gru": hibrido,
    "dlinear": dlinear,
}


def main(nomes, variantes=VARIANTES, seeds=(SEED,)):
    b = load_base()
    av, tv = b.idx["validacao"]
    at, tt = b.idx["teste"]
    hist_dir = RESULT_DIR / "historico"
    hist_dir.mkdir(parents=True, exist_ok=True)
    for variante in variantes:
        tf_ = Transformador(b, variante)
        Xtr, Ytr = tf_.X(*b.treino), tf_.Y(*b.treino)
        Xmon, Ymon = tf_.X(*b.val_mon), tf_.Y(*b.val_mon)
        Xv = tf_.X(av, tv)
        Xt = tf_.X(at, tt)
        for nome, seed in [(n, s) for n in nomes for s in seeds]:
            t0 = time.time()
            keras.utils.set_random_seed(seed)
            m = MODELOS[nome](Xtr.shape[1:])
            m.compile(optimizer=keras.optimizers.Adam(1e-3), loss=perda)
            h = m.fit(Xtr, Ytr, validation_data=(Xmon, Ymon), epochs=EPOCHS, batch_size=BATCH, verbose=0,
                      callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
            s_val = m.predict(Xv, batch_size=8192, verbose=0)
            s_test = m.predict(Xt, batch_size=8192, verbose=0)
            rotulo = variante if seed == SEED else f"{variante}_s{seed}"
            (hist_dir / f"{nome}__{rotulo}.json").write_text(json.dumps(h.history))
            avaliar(nome, rotulo, s_val, b.Y[av, tv], s_test, b.Y[at, tt], tt,
                    extra={"epocas": len(h.history["loss"]), "parametros": m.count_params(),
                           "segundos": round(time.time() - t0, 1), "seed": seed})


if __name__ == "__main__":
    # python -m src.exp_profundos --sementes 1,2,3   -> repete o dado bruto com outras sementes
    args = sys.argv[1:]
    if args[:1] == ["--sementes"]:
        main(list(MODELOS), variantes=("bruto",), seeds=tuple(int(s) for s in args[1].split(",")))
    else:
        main(args or list(MODELOS))
