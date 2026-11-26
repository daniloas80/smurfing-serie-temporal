"""
Base de sequências para todos os modelos (tabulares e profundos).

Cada exemplo é (conta a, janela t): entrada = últimas L=8 janelas (48h) das 10
variáveis brutas + 4 canais de calendário (exógenas conhecidas de antemão);
saída = [y_h1, y_h2, y_h3, y_h4, y] (+6h, +12h, +18h, +24h e "próximas 24h").

Variantes de pré-processamento (estudo de ablação):
  bruto  — log1p das contagens/volumes (transformação pontual, sem ajuste)
  t1     — decomposição causal: tendência = média móvel para trás de 24h;
           sazonalidade diária (período 4 janelas) estimada SÓ no treino;
           entrada = [tendência, resíduo]
  t2     — domínio da frequência: FFT da janela de 48h de cada exemplo,
           zera as componentes de alta frequência (períodos < 16h) e volta
           ao tempo (filtro passa-baixa local, só olha a própria janela)
  t1t2   — tendência + resíduo filtrado pela FFT

Anti-vazamento: médias móveis só para trás, perfil sazonal e z-score
ajustados apenas com exemplos do treino, elegibilidade causal.

Uso:
    python -m src.dataset   # gera data_processed/base.npz
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .pipeline import ALL_WINDOWS, HORIZONS

SEED = 42
L = 8                       # 48h de histórico
N_TRAIN_T = 28              # janelas 0..27 = 01–07/09 (treino)
N_VAL_T = 4                 # 28..31 = 08/09 (validação); 32..39 = 09–10/09 (teste)
N_NEG_TREINO = 100_000      # amostra de negativos para treinar (todos os positivos entram)
N_NEG_VAL_MONITOR = 30_000  # amostra de negativos da validação para early stopping
FFT_KEEP = 3                # mantém as frequências 0,1,2 de 0..4 (corta períodos < 16h)
VARIANTES = ("bruto", "t1", "t2", "t1t2")
ALVOS = [f"y_h{h}" for h in HORIZONS] + ["y"]

RAW_COLS = ["n_out", "n_in", "volume_out", "volume_in", "n_dest_distinct",
            "n_dest_new", "n_moedas_out", "n_moedas_in", "frac_ach", "tempo_medio_h"]
LOG_COLS = [c for c in RAW_COLS if c != "frac_ach"]
I_DEST_NEW = RAW_COLS.index("n_dest_new")


def build_base():
    grid = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet")
    grid = grid.sort_values(["account", "window_start"]).reset_index(drop=True)
    n_acc = grid["account"].nunique()
    n_t = len(ALL_WINDOWS)
    assert len(grid) == n_acc * n_t
    V = grid[RAW_COLS].to_numpy(np.float32).reshape(n_acc, n_t, len(RAW_COLS))
    E = grid["elegivel"].to_numpy(np.int8).reshape(n_acc, n_t)
    Y = grid[ALVOS].to_numpy(np.int8).reshape(n_acc, n_t, len(ALVOS))
    accounts = grid["account"].to_numpy()[::n_t]
    np.savez_compressed(config.PROCESSED_DIR / "base.npz", V=V, E=E, Y=Y, accounts=accounts)
    return V, E, Y


@dataclass
class Base:
    V: np.ndarray          # (A, 40, 10) bruto, sem log
    E: np.ndarray          # (A, 40) elegível
    Y: np.ndarray          # (A, 40, 5)
    cal: np.ndarray        # (40+L-1, 4) calendário
    idx: dict              # split -> (a, t) arrays
    treino: tuple          # (a, t) da amostra de treino
    val_mon: tuple         # (a, t) da amostra de validação para monitorar


def calendar_features() -> np.ndarray:
    """Calendário de L-1 janelas antes do início até o fim; índice = t + offset (sem negativos)."""
    w = pd.date_range(ALL_WINDOWS[0] - (L - 1) * pd.Timedelta("6h"), periods=len(ALL_WINDOWS) + L - 1, freq="6h")
    hour = w.hour.to_numpy()
    dow = w.day_of_week.to_numpy()
    return np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                     np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)], axis=1).astype(np.float32)


def load_base() -> Base:
    d = np.load(config.PROCESSED_DIR / "base.npz", allow_pickle=True)
    V, E, Y = d["V"], d["E"], d["Y"]
    t_all = np.arange(V.shape[1])
    split_t = {"treino": t_all < N_TRAIN_T,
               "validacao": (t_all >= N_TRAIN_T) & (t_all < N_TRAIN_T + N_VAL_T),
               "teste": t_all >= N_TRAIN_T + N_VAL_T}
    idx = {}
    for s, mask_t in split_t.items():
        a, t = np.nonzero((E == 1) & mask_t[None, :])
        idx[s] = (a, t)

    rng = np.random.default_rng(SEED)

    def amostra(a, t, n_neg):
        y = Y[a, t, -1]
        pos = np.nonzero(Y[a, t].max(axis=1) == 1)[0]
        neg = np.nonzero(y == 0)[0]
        neg = rng.choice(neg, size=min(n_neg, len(neg)), replace=False)
        sel = rng.permutation(np.concatenate([pos, neg]))
        return a[sel], t[sel]

    treino = amostra(*idx["treino"], N_NEG_TREINO)
    val_mon = amostra(*idx["validacao"], N_NEG_VAL_MONITOR)
    return Base(V, E, Y, calendar_features(), idx, treino, val_mon)


# ---------- transformações ----------

def _log(V: np.ndarray) -> np.ndarray:
    out = V.copy()
    for c in LOG_COLS:
        i = RAW_COLS.index(c)
        out[..., i] = np.log1p(out[..., i])
    return out


def _trend_causal(X: np.ndarray, n: int = 4) -> np.ndarray:
    """Média móvel para trás (inclui t) sobre o eixo do tempo; início com janela parcial."""
    cs = np.cumsum(X, axis=1, dtype=np.float64)
    out = cs.copy()
    out[:, n:] = cs[:, n:] - cs[:, :-n]
    cnt = np.minimum(np.arange(1, X.shape[1] + 1), n)[None, :, None]
    return (out / cnt).astype(np.float32)


class Transformador:
    """Ajusta (só no treino) e aplica a representação de uma variante."""

    def __init__(self, base: Base, variante: str):
        assert variante in VARIANTES
        self.b = base
        self.variante = variante
        self.Vlog = _log(base.V)
        if variante in ("t1", "t1t2"):
            self.trend = _trend_causal(self.Vlog)
            det = self.Vlog - self.trend
            a, t = base.idx["treino"]
            slot = t % 4
            self.saz = np.stack([det[a[slot == s], t[slot == s]].mean(axis=0) for s in range(4)])  # (4, 10)
            self.resid = det - self.saz[np.arange(self.Vlog.shape[1]) % 4][None]
        a, t = base.treino
        Xtr = self._seq(a, t)
        self.mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(axis=0)
        self.sd = Xtr.reshape(-1, Xtr.shape[-1]).std(axis=0) + 1e-6

    def _janela(self, M: np.ndarray, a: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Últimas L janelas (t-L+1..t) de M[a]; antes do início, zeros."""
        pad = np.concatenate([np.zeros((M.shape[0], L - 1, M.shape[2]), M.dtype), M], axis=1)
        offs = np.arange(L)[None, :]
        return pad[a[:, None], t[:, None] + offs]  # (n, L, C)

    @staticmethod
    def _passa_baixa(W: np.ndarray) -> np.ndarray:
        F = np.fft.rfft(W, axis=1)
        F[:, FFT_KEEP:] = 0
        return np.fft.irfft(F, n=W.shape[1], axis=1).astype(np.float32)

    def _seq(self, a, t) -> np.ndarray:
        v = self.variante
        if v == "bruto":
            X = self._janela(self.Vlog, a, t)
        elif v == "t2":
            X = self._passa_baixa(self._janela(self.Vlog, a, t))
        else:
            tr = self._janela(self.trend, a, t)
            rs = self._janela(self.resid, a, t)
            if v == "t1t2":
                rs = self._passa_baixa(rs)
            X = np.concatenate([tr, rs], axis=2)
        cal = self.b.cal[t[:, None] + np.arange(L)[None, :]]
        return np.concatenate([X, cal], axis=2).astype(np.float32)

    def X(self, a, t, chunk: int = 500_000) -> np.ndarray:
        partes = [(self._seq(a[i:i + chunk], t[i:i + chunk]) - self.mu) / self.sd
                  for i in range(0, len(a), chunk)]
        return np.concatenate(partes).astype(np.float32)

    def Y(self, a, t) -> np.ndarray:
        return self.b.Y[a, t].astype(np.float32)


def dia_do_teste(t: np.ndarray) -> np.ndarray:
    return ALL_WINDOWS[t].normalize().to_numpy()


def main():
    V, E, Y = build_base()
    print(f"base.npz: V={V.shape}, elegíveis={int(E.sum()):,}")
    b = load_base()
    for s, (a, t) in b.idx.items():
        print(f"{s}: {len(a):,} linhas elegíveis, positivos por alvo: "
              f"{dict(zip(ALVOS, Y[a, t].sum(axis=0).tolist()))}")
    print(f"amostra de treino: {len(b.treino[0]):,} (positivos: {int(Y[b.treino].max(axis=1).sum())})")
    for v in VARIANTES:
        tf = Transformador(b, v)
        Xs = tf.X(b.treino[0][:5], b.treino[1][:5])
        print(f"variante {v}: X de exemplo {Xs.shape}")


if __name__ == "__main__":
    main()
