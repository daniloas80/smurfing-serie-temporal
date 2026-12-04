"""
Quadro comparativo Via 1 (Etapa C) × Via 2 (comitês dos modelos do trabalho)
× Via 3 (modelos de PCC0108 e seus comitês) × misto.

Regras de escolha: o "melhor" de cada categoria é o de maior PR-AUC na
VALIDAÇÃO; o teste só é lido para reportar. A coluna "melhor no teste" mostra
o teto otimista (escolhido olhando o teste) apenas como referência.

Incerteza: bootstrap pareado por CONTA (as janelas de uma mesma conta saem
juntas, porque os positivos de um fan-out se repetem em janelas seguidas),
B = 1000 réplicas, mesmas réplicas para todos os modelos → IC 95% da PR-AUC e
P(Δ > 0) contra a referência (melhor individual da Etapa C pela validação).

Uso:
    python -m src.comites.consolidar
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import config
from ..avaliacao import RESULT_DIR, SCORES_DIR
from ..consolidar import AZUL, AMARELO, AQUA, CINZA, LARANJA, MAGENTA, TINTA, TINTA2, estilo
from .comum import J, RES_C, SCORES_C, Ctx
from .heterogeneos import pools

FIG = config.FIGURAS_DIR
B = 1000
NOMES = {"arvore_decisao": "Árvore", "xgboost": "XGBoost", "cnn1d": "CNN-1D", "wavenet": "WaveNet",
         "simple_rnn": "SimpleRNN", "lstm": "LSTM", "gru": "GRU", "hibrido_conv_gru": "Híbrido Conv1D+GRU",
         "dlinear": "DLinear", "knn": "kNN", "nb": "Naive Bayes", "lr": "Reg. Logística", "svm": "SVM linear",
         "mlp": "MLP", "rf": "Random Forest", "et": "ExtraTrees", "ada": "AdaBoost", "lgbm": "LightGBM",
         "hgb": "HistGB", "regra_24h": "Regra 24h (domínio)"}
POOLS = {"v2": "modelos do trabalho", "v3": "modelos de PCC0108", "misto": "Via 2 + Via 3",
         "comites": "comitê de comitês"}


def carregar() -> pd.DataFrame:
    return pd.DataFrame([json.loads(f.read_text()) for f in sorted(RES_C.glob("*.json"))])


def rotulo(r) -> str:
    t = r["tag"]
    if t.startswith(("v2__", "v3__")):
        cfg = f" [{r['config']}]" if isinstance(r.get("config"), str) else ""
        var = f" ({r['variante']})" if r["variante"] != "bruto" else ""
        return f"{NOMES[r['modelo']]}{cfg}{var}"
    if t.startswith(("v2bag__", "v3bag__")):
        return f"Bagging {NOMES[r['modelo']]} n={r['n_modelos']}"
    membros = ", ".join(NOMES[m.split("__")[1]] + ("" if not m.startswith(("v2bag", "v3bag")) else "*")
                        for m in r["membros"]) if r["combo"] != "todos" else f"{len(r['membros'])} membros"
    if t.startswith("het__"):
        return f"Votação {r['metodo']} {r['combo']} ({membros})"
    if t.startswith("stk__"):
        return f"Stacking meta={r['metodo']} {r['combo']} ({membros})"
    if t.startswith("var__"):
        nome = "todos os modelos" if r["combo"] == "todos" else NOMES[r["combo"]]
        return f"Variantes ({nome}) {r['metodo']}"
    return t


def score_teste(tag: str) -> np.ndarray:
    if tag.startswith("etapa_c:"):
        return np.load(SCORES_DIR / f"{tag.split(':')[1]}.npy")[:, J]
    p = SCORES_C / f"{tag}__test_y.npy"
    return np.load(p) if p.exists() else np.load(SCORES_C / f"{tag}__test.npy")[:, J]


# ---------- bootstrap pareado por conta ----------

class Bootstrap:
    def __init__(self, ctx: Ctx):
        self.y = ctx.yt[:, J].astype(np.float64)
        self.conta = ctx.at
        rng = np.random.default_rng(42)
        n_contas = int(self.conta.max()) + 1
        self.W = rng.poisson(1.0, size=(B, n_contas)).astype(np.float32)

    def prep(self, s):
        o = np.argsort(-s, kind="stable")
        ss = s[o]
        fim = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1]       # último índice de cada grupo de empate
        return o, fim, self.y[o]

    @staticmethod
    def ap(y, w, fim):
        tp = np.cumsum(w * y)[fim]
        tot = np.cumsum(w)[fim]
        r = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, r]) * tp / tot))

    def rodar(self, scores: dict[str, np.ndarray]) -> pd.DataFrame:
        preps = {k: self.prep(s) for k, s in scores.items()}
        out = {k: np.empty(B) for k in scores}
        for b in range(B):
            w_linha = self.W[b][self.conta]
            for k, (o, fim, ys) in preps.items():
                out[k][b] = self.ap(ys, w_linha[o].astype(np.float64), fim)
        return pd.DataFrame(out)


# ---------- seleção ----------

def melhor(df, mask) -> pd.Series:
    d = df[mask]
    return d.loc[d["pr_auc_val"].idxmax()]


def quadro(df: pd.DataFrame, etapa_c: pd.DataFrame) -> list[dict]:
    t = df["tag"]
    nat = t.str.match(r"^v3__(rf|et|ada|lgbm|hgb)__")
    cats = [
        ("Via 1", "Melhor individual (escolhido na validação)", t.str.startswith("v2__")),
        ("Via 2", "Homogêneo (Bagging)", t.str.startswith("v2bag__")),
        ("Via 2", "Heterogêneo (votação)", t.str.startswith("het__v2__")),
        ("Via 2", "Stacking", t.str.startswith("stk__v2__")),
        ("Via 2", "Entre variantes (ablação)", t.str.startswith("var__")),
        ("Via 3", "Melhor individual", t.str.startswith("v3__")),
        ("Via 3", "Homogêneo (Bagging ou ensemble nativo)", t.str.startswith("v3bag__") | nat),
        ("Via 3", "Heterogêneo (votação)", t.str.startswith("het__v3__")),
        ("Via 3", "Stacking", t.str.startswith("stk__v3__")),
        ("Misto", "Heterogêneo (votação)", t.str.startswith("het__misto__")),
        ("Misto", "Stacking", t.str.startswith("stk__misto__")),
        ("Misto", "Comitê de comitês (votação)", t.str.startswith("het__comites__")),
        ("Misto", "Comitê de comitês (stacking)", t.str.startswith("stk__comites__")),
    ]
    linhas = []
    regra = etapa_c[etapa_c["modelo"] == "regra_24h"].iloc[0]
    linhas.append({"via": "Via 1", "categoria": "Baseline de domínio", "escolhido": "Regra 24h (domínio)",
                   "tag": "etapa_c:regra_24h__bruto", "pr_auc_val": np.nan, **regra[METR].to_dict(),
                   "inicio": None, "n_modelos": 0, "melhor_no_teste": np.nan})
    top_teste = etapa_c[~etapa_c["modelo"].str.startswith(("naive", "regra"))].sort_values("pr_auc").iloc[-1]
    linhas.append({"via": "Via 1", "categoria": "Melhor individual (escolhido no teste, Etapa C)",
                   "escolhido": f"{NOMES.get(top_teste['modelo'], top_teste['modelo'])} ({top_teste['variante']})",
                   "tag": f"etapa_c:{top_teste['modelo']}__{top_teste['variante']}", "pr_auc_val": np.nan,
                   **top_teste[METR].to_dict(), "inicio": None, "n_modelos": 1, "melhor_no_teste": np.nan})
    for via, cat, mask in cats:
        if not mask.any():
            continue
        r = melhor(df, mask)
        linhas.append({"via": via, "categoria": cat, "escolhido": rotulo(r), "tag": r["tag"],
                       "pr_auc_val": r["pr_auc_val"], **r[METR].to_dict(), "inicio": r["inicio"],
                       "n_modelos": r["n_modelos"], "segundos": r.get("segundos"),
                       "melhor_no_teste": df[mask]["pr_auc"].max()})
    return linhas


METR = ["pr_auc", "recall@10", "recall@20", "recall@50", "f1", "acc_balanceada"]


# ---------- figuras ----------

def fig_tamanho(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    cores = [AZUL, LARANJA, AQUA, MAGENTA, AMARELO, CINZA, "#7a5cd6", "#3f9fbf", "#b0543a"]
    for ax, via, titulo in [(axes[0], "2", "Via 2 — modelos do trabalho"), (axes[1], "3", "Via 3 — modelos de PCC0108")]:
        bag = df[df["tag"].str.startswith(f"v{via}bag__")]
        for cor, (m, g) in zip(cores, bag.groupby("modelo")):
            ind = df[df["tag"] == (f"v2__{m}__bruto" if via == "2" else f"v3__{m}__{g['config'].iloc[0]}")]
            ns = [1] + g["n_modelos"].tolist()
            v = ind["pr_auc"].tolist() + g["pr_auc"].tolist()
            ordem = np.argsort(ns)
            ax.plot(np.array(ns)[ordem], np.array(v)[ordem], marker="o", ms=5, lw=2, color=cor, label=NOMES[m])
        ax.set_xticks([1, 5, 10, 20])
        ax.set_xlabel("tamanho do comitê (n)", color=TINTA2, fontsize=9)
        ax.set_title(titulo, fontsize=10, color=TINTA, loc="left")
        estilo(ax)
        ax.legend(frameon=False, fontsize=7.5, ncol=2)
    axes[0].set_ylabel("PR-AUC no teste", color=TINTA2, fontsize=9)
    fig.suptitle("Efeito do tamanho do comitê homogêneo (Bagging, dado bruto)", fontsize=11, color=TINTA,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_comites_tamanho.png", dpi=180)
    plt.close(fig)


def fig_correlacao(ctx: Ctx, tags: list[str]):
    rng = np.random.default_rng(42)
    y = ctx.yt[:, J] == 1
    amostra = np.r_[np.nonzero(y)[0], rng.choice(np.nonzero(~y)[0], 200_000, replace=False)]
    S = np.stack([score_teste(t)[amostra] for t in tags], axis=1)
    R = spearmanr(S).statistic
    nomes = [NOMES[t.split("__")[1]] for t in tags]
    fig, ax = plt.subplots(figsize=(8.2, 7))
    im = ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(tags)):
        for j in range(len(tags)):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if R[i, j] > 0.6 else TINTA)
    ax.set_xticks(range(len(tags)), nomes, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(tags)), nomes, fontsize=8)
    ax.tick_params(length=0, colors=TINTA2)
    for s in ax.spines.values():
        s.set_visible(False)
    n2 = sum(t.startswith("v2__") for t in tags)
    ax.axhline(n2 - 0.5, color=LARANJA, lw=1.5)
    ax.axvline(n2 - 0.5, color=LARANJA, lw=1.5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax.set_title("Correlação de Spearman entre os scores no teste (alvo 24h)\n"
                 "acima/esquerda da linha: Via 2; abaixo/direita: Via 3", fontsize=10, color=TINTA, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_comites_correlacao.png", dpi=180)
    plt.close(fig)
    return pd.DataFrame(R, index=tags, columns=tags), n2


def fig_quadro(q: pd.DataFrame):
    q = q.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(q) + 1.2))
    cor = {"Via 1": CINZA, "Via 2": AZUL, "Via 3": LARANJA, "Misto": AQUA}
    for i, (_, r) in enumerate(q.iterrows()):
        c = cor[r["via"]]
        if not np.isnan(r["ic_inf"]):
            ax.plot([r["ic_inf"], r["ic_sup"]], [i, i], color=c, lw=2, alpha=0.5)
        ax.plot(r["pr_auc"], i, "o", color=c, ms=7)
    ref = q[q["categoria"].str.startswith("Melhor individual (escolhido na")]["pr_auc"].iloc[0]
    ax.axvline(ref, color=CINZA, ls="--", lw=1)
    ax.set_yticks(range(len(q)), [f"{r['via']} · {r['categoria']}" for _, r in q.iterrows()], fontsize=8)
    ax.set_xlabel("PR-AUC no teste (IC 95%, bootstrap por conta)", color=TINTA2, fontsize=9)
    estilo(ax)
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_title("Quadro comparativo — melhor de cada categoria (escolhido na validação)", fontsize=10,
                 color=TINTA, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_comites_quadro.png", dpi=180)
    plt.close(fig)


# ---------- relatório ----------

def md(d: pd.DataFrame, fmt="{:.3f}") -> str:
    d = d.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "—" if pd.isna(v) else fmt.format(v))
    return d.to_markdown(index=False)


def main():
    ctx = Ctx()
    df = carregar()
    etapa_c = pd.DataFrame([json.loads(f.read_text()) for f in RESULT_DIR.glob("*__*.json")
                            if f.stem.split("__")[1] in ("bruto", "t1", "t2", "t1t2") and not f.stem.startswith("1nn")])
    q = pd.DataFrame(quadro(df, etapa_c))

    print("bootstrap…", flush=True)
    bs = Bootstrap(ctx)
    ok = bs.ap(ctx.yt[:, J].astype(float), np.ones(len(ctx.at)), bs.prep(score_teste(q["tag"].iloc[2]))[1])
    boot = bs.rodar({t: score_teste(t) for t in q["tag"]})
    ref_tag = q[q["categoria"] == "Melhor individual (escolhido na validação)"]["tag"].iloc[0]
    q["ic_inf"] = [boot[t].quantile(0.025) for t in q["tag"]]
    q["ic_sup"] = [boot[t].quantile(0.975) for t in q["tag"]]
    q["delta"] = q["pr_auc"] - q.loc[q["tag"] == ref_tag, "pr_auc"].iloc[0]
    q["p_delta>0"] = [(boot[t] > boot[ref_tag]).mean() if t != ref_tag else np.nan for t in q["tag"]]
    fig_quadro(q)
    fig_tamanho(df)
    p = pools()
    R, n2 = fig_correlacao(ctx, p["misto"])

    q_out = q.assign(**{"PR-AUC [IC 95%]": [f"{r.pr_auc:.3f} [{r.ic_inf:.3f}; {r.ic_sup:.3f}]" for r in q.itertuples()],
                        "início": [f"{i[0]}/{i[1]}" if isinstance(i, list) else "0/14" for i in q["inicio"]]})
    cols = ["via", "categoria", "escolhido", "pr_auc_val", "PR-AUC [IC 95%]", "delta", "p_delta>0",
            "recall@10", "recall@20", "recall@50", "f1", "acc_balanceada", "início", "n_modelos",
            "melhor_no_teste"]
    out = ["# Comitês de classificadores — resultados\n",
           "Experimento adicional à Etapa C (nada da Etapa C foi alterado). Teste: 09–10/09, 2.079.262 linhas, "
           "102 positivos no alvo de 24h. Em cada categoria o escolhido é o de maior PR-AUC na **validação** "
           "(08/09); `melhor_no_teste` é o teto otimista da categoria, só para referência. `delta` e "
           "`p_delta>0`: diferença de PR-AUC e probabilidade bootstrap (pareado por conta, B = 1000) de superar "
           f"a referência `{ref_tag}` (melhor individual da Etapa C pela validação).\n",
           "## Quadro comparativo\n", md(q_out[cols]),
           "\n## Por horizonte (PR-AUC e recall@50 no teste)\n"]
    linhas_h = []
    for r in q.itertuples():
        if r.tag.startswith("etapa_c:"):
            h = json.loads((RESULT_DIR / f"{r.tag.split(':')[1]}.json").read_text())["horizonte"]
        else:
            h = df[df["tag"] == r.tag].iloc[0]["horizonte"]
        linha = {"via": r.via, "categoria": r.categoria}
        for k in range(1, 5):
            linha[f"PR-AUC +{6 * k}h"] = h[f"y_h{k}"]["pr_auc"]
        for k in range(1, 5):
            linha[f"R@50 +{6 * k}h"] = h[f"y_h{k}"]["recall@50"]
        linhas_h.append(linha)
    out.append(md(pd.DataFrame(linhas_h)))

    for titulo, pref in [("Via 2 — individuais refeitos (4 variantes)", "v2__"),
                         ("Via 2 — Bagging", "v2bag__"), ("Via 3 — individuais", "v3__"),
                         ("Via 3 — Bagging", "v3bag__"), ("Comitê entre variantes", "var__")]:
        d = df[df["tag"].str.startswith(pref)].sort_values("pr_auc_val", ascending=False)
        d = d.assign(modelo_=[rotulo(r) for _, r in d.iterrows()])
        out += [f"\n## {titulo}\n", md(d[["modelo_", "pr_auc_val", "pr_auc", "recall@50", "f1", "acc_balanceada"]]
                                        .rename(columns={"modelo_": "modelo"}))]
    for pool, desc in POOLS.items():
        d = df[df["tag"].str.startswith((f"het__{pool}__", f"stk__{pool}__"))].sort_values("pr_auc_val",
                                                                                          ascending=False)
        d = d.assign(modelo_=[rotulo(r) for _, r in d.iterrows()])
        out += [f"\n## Heterogêneos e stacking — pool `{pool}` ({desc})\n",
                f"Membros por PR-AUC na validação: " + ", ".join(
                    f"{NOMES[t.split('__')[1]]}{'*' if 'bag' in t else ''}" for t in
                    sorted(p[pool], key=lambda t: -df.set_index('tag').loc[t, 'pr_auc_val'])) + "\n",
                md(d[["modelo_", "pr_auc_val", "pr_auc", "recall@50", "f1", "acc_balanceada"]].head(15)
                   .rename(columns={"modelo_": "comitê"}))]
    iu = np.triu_indices(n2, 1)
    Rv = R.values
    v3 = np.arange(n2, len(R))
    out += ["\n## Diversidade (correlação de Spearman dos scores no teste)\n",
            f"- média entre modelos da Via 2: {Rv[:n2, :n2][iu].mean():.2f}",
            f"- média entre modelos da Via 3: {Rv[np.ix_(v3, v3)][np.triu_indices(len(v3), 1)].mean():.2f}",
            f"- média Via 2 × Via 3: {Rv[:n2, n2:].mean():.2f}\n",
            "(*) = membro que já é um comitê homogêneo (Bagging).\n"]
    (config.RELATORIOS_DIR / "relatorio_comites.md").write_text("\n".join(out) + "\n")
    q.to_csv(RES_C / "quadro_comparativo.csv", index=False)
    print("\n".join(out))
    print(f"(conferência do AP ponderado com pesos 1: {ok:.4f} == {q['pr_auc'].iloc[2]:.4f})")


if __name__ == "__main__":
    main()
