"""
Consolida os resultados: tabela geral, ablação, comparação na amostra do DTW,
curvas por horizonte e curvas de aprendizado.

Uso:
    python -m src.consolidar
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score

from . import config
from .avaliacao import RESULT_DIR, SCORES_DIR
from .dataset import ALVOS, VARIANTES, dia_do_teste, load_base

FIG = config.FIGURAS_DIR
AZUL, LARANJA, AQUA, AMARELO, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
CINZA, TINTA, TINTA2 = "#8d8d86", "#1f1f1d", "#5f5e58"
ORDEM = ["naive_persistencia", "naive_sazonal", "regra_24h", "arvore_decisao", "xgboost",
         "cnn1d", "wavenet", "simple_rnn", "lstm", "gru", "hibrido_conv_gru", "dlinear"]
NOMES = {"naive_persistencia": "Naive (persistência)", "naive_sazonal": "Naive (sazonal, t−4)",
         "regra_24h": "Regra 24h (domínio)", "arvore_decisao": "Árvore de decisão", "xgboost": "XGBoost",
         "cnn1d": "CNN-1D", "wavenet": "WaveNet", "simple_rnn": "SimpleRNN", "lstm": "LSTM", "gru": "GRU",
         "hibrido_conv_gru": "Híbrido Conv1D+GRU", "dlinear": "DLinear (bônus)", "1nn_dtw": "1-NN + DTW"}


def estilo(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c9c8c2")
    ax.tick_params(colors=TINTA2, labelsize=9)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def carregar(com_sementes: bool = False) -> pd.DataFrame:
    linhas = []
    for f in sorted(RESULT_DIR.glob("*__*.json")):
        r = json.loads(f.read_text())
        if r["modelo"] == "1nn_dtw" or (not com_sementes and r["variante"] not in VARIANTES):
            continue
        linhas.append(r)
    df = pd.DataFrame(linhas)
    df["ordem"] = df["modelo"].map({m: i for i, m in enumerate(ORDEM)})
    return df.sort_values(["ordem", "variante"])


def variacao_sementes() -> pd.DataFrame | None:
    """Média ± desvio das métricas dos modelos profundos (dado bruto) entre sementes."""
    df = carregar(com_sementes=True)
    df = df[df["variante"].str.match(r"^bruto(_s\d+)?$")]
    n = df.groupby("modelo")["variante"].nunique()
    df = df[df["modelo"].isin(n[n > 1].index)]
    if df.empty:
        return None
    agg = df.groupby("modelo").agg(sementes=("variante", "nunique"),
                                   pr_auc_media=("pr_auc", "mean"), pr_auc_dp=("pr_auc", "std"),
                                   r50_media=("recall@50", "mean"), r50_dp=("recall@50", "std"))
    agg = agg.reindex([m for m in ORDEM if m in agg.index]).reset_index()
    return agg


def tabela_geral(df: pd.DataFrame) -> pd.DataFrame:
    """Para cada modelo, a variante escolhida pela PR-AUC da validação não existe aqui —
    reportamos o dado bruto e a melhor variante no teste, marcando isso no texto."""
    cols = ["modelo", "variante", "pr_auc", "recall@10", "recall@20", "recall@50", "f1", "acc_balanceada"]
    return df[cols]


def comparacao_dtw(df: pd.DataFrame) -> pd.DataFrame:
    b = load_base()
    at, tt = b.idx["teste"]
    amostra = np.load(RESULT_DIR / "amostra_dtw_indices.npy")
    y = b.Y[at[amostra], tt[amostra], -1]
    linhas = []
    for _, r in df[df["variante"] == "bruto"].iterrows():
        s = np.load(SCORES_DIR / f"{r['modelo']}__bruto.npy")[amostra, -1]
        pred = s >= r["limiar_val"]
        linhas.append({"modelo": r["modelo"], "pr_auc_amostra": average_precision_score(y, s),
                       "f1_amostra": f1_score(y, pred, zero_division=0),
                       "acc_balanceada_amostra": balanced_accuracy_score(y, pred)})
    d = json.loads((RESULT_DIR / "1nn_dtw__bruto.json").read_text())
    linhas.append({k: d[k] for k in ["modelo", "pr_auc_amostra", "f1_amostra", "acc_balanceada_amostra"]})
    return pd.DataFrame(linhas)


def inicio_vs_andamento(df: pd.DataFrame) -> pd.DataFrame:
    """
    Separa os positivos do teste em 'em andamento' (a conta já tinha feito alguma
    transferência fan-out até t) e 'início' (nenhuma antes de t) e conta quantos
    de cada grupo entram nos 50 alertas/dia. Usa o rótulo só para a análise.
    """
    b = load_base()
    at, tt = b.idx["teste"]
    fo_win = np.zeros(b.Y.shape[:2], bool)
    fo_win[:, 1:] = b.Y[:, :-1, 0] == 1           # fan-out na janela t <=> y_h1(t-1)
    ja = np.maximum.accumulate(fo_win, axis=1)[at, tt]
    y = b.Y[at, tt, -1] == 1
    dia = dia_do_teste(tt)
    linhas = []
    for _, r in df[df["variante"] == "bruto"].iterrows():
        s = np.load(SCORES_DIR / f"{r['modelo']}__bruto.npy")[:, -1]
        top = pd.DataFrame({"s": s, "y": y, "g": ja, "d": dia}).groupby("d", group_keys=False).apply(
            lambda g: g.nlargest(50, "s"))
        linhas.append({"modelo": r["modelo"],
                       "em_andamento": f"{int((top.y & top.g).sum())}/{int((y & ja).sum())}",
                       "inicio": f"{int((top.y & ~top.g).sum())}/{int((y & ~ja).sum())}"})
    return pd.DataFrame(linhas)


def fig_ablacao(df: pd.DataFrame):
    piv = df[df["variante"].isin(VARIANTES)].pivot(index="modelo", columns="variante", values="pr_auc")
    piv = piv.reindex([m for m in ORDEM if m in piv.index])[list(VARIANTES)].dropna(subset=["t1"])
    delta = piv.sub(piv["bruto"], axis=0)
    lim = np.nanmax(np.abs(delta.values[:, 1:])) or 1
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [LARANJA, "#f1f0ec", AZUL])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(piv) + 1.4))
    ax.imshow(delta.values, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v, d = piv.values[i, j], delta.values[i, j]
            txt = f"{v:.3f}" if j == 0 else f"{v:.3f}\n({d:+.3f})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=TINTA)
    ax.set_xticks(range(4), ["Bruto", "T1 decomposição", "T2 FFT passa-baixa", "T1 + T2"])
    ax.set_yticks(range(len(piv)), [NOMES[m] for m in piv.index])
    ax.tick_params(length=0, labelsize=9, colors=TINTA2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("PR-AUC no teste por variante de pré-processamento\n(entre parênteses: diferença para o dado bruto; azul = ganho)",
                 fontsize=10, color=TINTA, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablacao_pr_auc.png", dpi=180)
    plt.close(fig)
    return piv, delta


def fig_horizonte(df: pd.DataFrame):
    bruto = df[df["variante"] == "bruto"].set_index("modelo")
    treinados = [m for m in ORDEM[3:] if m in bruto.index]
    top = sorted(treinados, key=lambda m: -bruto.loc[m, "pr_auc"])[:4]
    series = [("regra_24h", CINZA)] + list(zip(top, [AZUL, LARANJA, AQUA, MAGENTA]))
    hs = [1, 2, 3, 4]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, met, titulo in [(axes[0], "pr_auc", "PR-AUC"), (axes[1], "recall@50", "recall@50 (50 alertas/dia)")]:
        for m, cor in series:
            v = [bruto.loc[m, "horizonte"][f"y_h{h}"][met] for h in hs]
            ax.plot(hs, v, color=cor, lw=2, marker="o", ms=6, label=NOMES[m],
                    ls="--" if m == "regra_24h" else "-")
        ax.set_xticks(hs, ["+6h", "+12h", "+18h", "+24h"])
        ax.set_title(titulo, fontsize=10, color=TINTA, loc="left")
        estilo(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Desempenho por horizonte de previsão (teste, dado bruto)", fontsize=11, color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_horizonte.png", dpi=180)
    plt.close(fig)


def fig_aprendizado():
    hist = RESULT_DIR / "historico"
    modelos = [m for m in ORDEM if (hist / f"{m}__bruto.json").exists()]
    if not modelos:
        return
    n = len(modelos)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.6 * rows), squeeze=False)
    for ax, m in zip(axes.flat, modelos):
        h = json.loads((hist / f"{m}__bruto.json").read_text())
        ep = np.arange(1, len(h["loss"]) + 1)
        ax.plot(ep, h["loss"], color=AZUL, lw=2, label="treino")
        ax.plot(ep, h["val_loss"], color=LARANJA, lw=2, label="validação")
        ax.set_title(NOMES[m], fontsize=9, color=TINTA, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        estilo(ax)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Curvas de aprendizado (perda ponderada por época, dado bruto)", fontsize=11, color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_curvas_aprendizado.png", dpi=180)
    plt.close(fig)


def md(df: pd.DataFrame, fmt="{:.3f}") -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: fmt.format(v))
    if "modelo" in d:
        d["modelo"] = d["modelo"].map(lambda m: NOMES.get(m, m))
    return d.to_markdown(index=False)


def main():
    df = carregar()
    geral = tabela_geral(df)
    piv, delta = fig_ablacao(df)
    fig_horizonte(df)
    fig_aprendizado()
    dtw = comparacao_dtw(df)

    melhor = df.loc[df.groupby("modelo")["pr_auc"].idxmax(), ["modelo", "variante", "pr_auc", "recall@50", "ordem"]]
    melhor = melhor.sort_values("ordem").drop(columns="ordem")
    andamento = inicio_vs_andamento(df)
    out = ["# Etapa C — Resultados consolidados\n",
           "Teste: 09–10/09, 2.079.262 linhas (conta × janela de 6h) elegíveis, 102 positivos no alvo de 24h. "
           "F1 e acurácia balanceada usam o limiar que maximiza o F1 na validação (08/09).\n",
           "## Tabela geral (alvo: fan-out nas próximas 24h)\n", md(geral),
           "\n## Ablação — PR-AUC por variante\n", md(piv.reset_index(), "{:.4f}"),
           "\n### Diferença para o dado bruto\n", md(delta.reset_index(), "{:+.4f}"),
           "\n## Melhor variante por modelo\n", md(melhor),
           "\n## Comparação com 1-NN + DTW (amostra: 102 positivos + 3.000 negativos do teste)\n", md(dtw),
           "\n## Por horizonte (dado bruto)\n"]
    linhas_h = []
    for _, r in df[df["variante"] == "bruto"].iterrows():
        linha = {"modelo": r["modelo"]}
        for h in range(1, 5):
            linha[f"PR-AUC +{6*h}h"] = r["horizonte"][f"y_h{h}"]["pr_auc"]
        for h in range(1, 5):
            linha[f"R@50 +{6*h}h"] = r["horizonte"][f"y_h{h}"]["recall@50"]
        linhas_h.append(linha)
    out.append(md(pd.DataFrame(linhas_h)))
    out += ["\n## Início × fan-out em andamento (top-50 alertas/dia, dado bruto)\n",
            "Em andamento = a conta já fez alguma transferência fan-out até o bloco t; início = nenhuma antes.\n",
            md(andamento)]
    sem = variacao_sementes()
    if sem is not None:
        out += ["\n## Variação entre sementes (XGBoost e redes, dado bruto)\n", md(sem, "{:.4f}")]
    (config.RELATORIOS_DIR / "relatorio_etapa_c.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
