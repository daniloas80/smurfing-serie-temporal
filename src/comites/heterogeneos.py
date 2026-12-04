"""
Comitês heterogêneos, stacking e comitê entre variantes — sobre os scores já
salvos (nenhum modelo-base é re-treinado aqui).

Conjuntos de membros (pools):
  v2       os 9 modelos da Etapa C no dado bruto
  v3       a melhor configuração (PR-AUC na validação) de cada família da Via 3
  misto    v2 ∪ v3
  comites  "comitê de comitês": o melhor comitê homogêneo de cada modelo
           (Bagging n = 5/10/20 escolhido na validação; RF, ExtraTrees,
           AdaBoost, LightGBM e HistGB entram como são, pois já são comitês)

Em cada pool os membros são ordenados pela PR-AUC na VALIDAÇÃO (X, Y, Z = 3
melhores) e combinados como na Parte II de PCC0108 — pares XY, XZ, YZ, trio
XYZ — mais top-5 e todos:
  soft       média dos scores levados a [0, 1] pela ECDF da validação
  ponderado  idem, com pesos ∝ PR-AUC na validação (round 4 de PCC0108)
  hard       fração de votos; cada membro vota com o próprio limiar de F1
             escolhido na validação

Stacking (Parte II-c de PCC0108): meta-classificador (Regressão Logística,
Árvore de profundidade 3, kNN k=5) sobre o logit dos scores-ECDF dos membros,
treinado na VALIDAÇÃO — o teste continua intocado. Para o limiar de F1 não
ser escolhido nos mesmos exemplos em que o meta-modelo foi ajustado, os scores
de validação são fora-da-dobra em 2 blocos TEMPORAIS (08/09 00–12h × 12–24h),
sem embaralhamento; o meta-modelo do teste é ajustado na validação inteira.

Comitê entre variantes: o mesmo modelo treinado em bruto, T1, T2 e T1+T2 —
a ablação de pré-processamento usada como fonte de diversidade.

Uso:
    python -m src.comites.heterogeneos
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from ..avaliacao import limiar_f1
from ..dataset import SEED, VARIANTES
from .comum import J, RES_C, Cronometro, Ctx, avaliar_c, carregar_json, carregar_scores, ecdf
from .via2 import BASE
from .via3 import CONFIGS

NATIVOS = ("rf", "et", "ada", "lgbm", "hgb")      # já são comitês homogêneos
FAMILIAS_V3 = ["knn"] + list(CONFIGS)


def melhor(prefixo: str) -> dict:
    rs = [carregar_json(f.stem) for f in RES_C.glob(f"{prefixo}*.json")]
    return max(rs, key=lambda r: r["pr_auc_val"])


def pools() -> dict[str, list[str]]:
    v2 = [f"v2__{m}__bruto" for m in BASE]
    v3 = [melhor(f"v3__{f}__")["tag"] for f in FAMILIAS_V3]
    comites = [melhor(f"v2bag__{m}__")["tag"] for m in BASE]
    comites += [melhor(f"v3bag__{f}__")["tag"] if f not in NATIVOS else melhor(f"v3__{f}__")["tag"]
                for f in FAMILIAS_V3]
    return {"v2": v2, "v3": v3, "misto": v2 + v3, "comites": comites}


class Membros:
    """Cache dos scores de cada membro já na escala ECDF, mais os votos (limiar de F1 da validação)."""

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.c = {}

    def __getitem__(self, tag):
        if tag not in self.c:
            sv, st = carregar_scores(tag)
            pv, pt = ecdf(sv, st)
            thr = np.array([limiar_f1(self.ctx.yv[:, j], sv[:, j]) for j in range(sv.shape[1])])
            r = carregar_json(tag)
            self.c[tag] = {"pv": pv, "pt": pt, "vv": sv >= thr, "vt": st >= thr, "w": r["pr_auc_val"],
                           "n": r["n_modelos"], "seg": r.get("segundos") or 0.0}
        return self.c[tag]


def combinar(M: Membros, tags: list[str], metodo: str):
    ms = [M[t] for t in tags]
    if metodo == "hard":
        return (sum(m["vv"].astype(np.float32) for m in ms) / len(ms),
                sum(m["vt"].astype(np.float32) for m in ms) / len(ms))
    w = np.array([m["w"] if metodo == "ponderado" else 1.0 for m in ms], np.float32)
    w = w / w.sum()
    return sum(wi * m["pv"] for wi, m in zip(w, ms)), sum(wi * m["pt"] for wi, m in zip(w, ms))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)


METAS = {
    "lr": lambda: LogisticRegression(class_weight="balanced", max_iter=1000),
    "arvore": lambda: DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
}


def stacking(ctx: Ctx, M: Membros, tags: list[str], meta: str):
    n_out = ctx.yv.shape[1]
    ov = np.zeros((len(ctx.av), n_out), np.float32)
    st = np.zeros((len(ctx.at), n_out), np.float32)
    dobra = ctx.tv >= np.median(np.unique(ctx.tv))          # 2 blocos temporais do dia de validação
    for j in range(n_out):
        Fv = _logit(np.stack([M[t]["pv"][:, j] for t in tags], axis=1))
        Ft = _logit(np.stack([M[t]["pt"][:, j] for t in tags], axis=1))
        y = ctx.yv[:, j]
        for d in (False, True):
            m = METAS[meta]().fit(Fv[dobra != d], y[dobra != d])
            ov[dobra == d, j] = m.predict_proba(Fv[dobra == d])[:, 1]
        st[:, j] = METAS[meta]().fit(Fv, y).predict_proba(Ft)[:, 1]
    return ov, st


def combos(tags: list[str], M: Membros) -> dict[str, list[str]]:
    ordem = sorted(tags, key=lambda t: -M[t]["w"])
    X, Y, Z = ordem[:3]
    out = {"XY": [X, Y], "XZ": [X, Z], "YZ": [Y, Z], "XYZ": [X, Y, Z], "top5": ordem[:5], "todos": ordem}
    return out


def meta_info(pool, grupo, metodo, nome_combo, tags, M, seg):
    return {"via": pool, "grupo": grupo, "metodo": metodo, "combo": nome_combo, "membros": tags,
            "n_modelos": int(sum(M[t]["n"] for t in tags)),
            "segundos": round(sum(M[t]["seg"] for t in tags) + seg, 1)}


def main():
    ctx = Ctx()
    M = Membros(ctx)
    for pool, tags in pools().items():
        print(f"\n=== pool {pool}: {tags}", flush=True)
        cs = combos(tags, M)
        for nome_c, membros in cs.items():
            for metodo in ("soft", "ponderado", "hard"):
                cr = Cronometro()
                sv, st = combinar(M, membros, metodo)
                avaliar_c(ctx, f"het__{pool}__{metodo}__{nome_c}", sv, st,
                          meta_info(pool, "heterogeneo", metodo, nome_c, membros, M, cr()), salvar="teste_y")
        for nome_c in ("XY", "XYZ", "todos"):
            for meta in METAS:
                if meta == "knn" and nome_c == "todos":
                    continue                       # kNN em ~19 dimensões × 2 milhões de consultas: inviável e sem sentido
                cr = Cronometro()
                sv, st = stacking(ctx, M, cs[nome_c], meta)
                avaliar_c(ctx, f"stk__{pool}__{meta}__{nome_c}", sv, st,
                          meta_info(pool, "stacking", meta, nome_c, cs[nome_c], M, cr()), salvar="teste_y")
    print("\n=== comitê entre variantes (Via 2)", flush=True)
    todas = []
    for m in BASE:
        tags = [f"v2__{m}__{v}" for v in VARIANTES]
        todas += tags
        for metodo in ("soft", "ponderado"):
            cr = Cronometro()
            sv, st = combinar(M, tags, metodo)
            avaliar_c(ctx, f"var__{m}__{metodo}", sv, st,
                      meta_info("v2", "variantes", metodo, m, tags, M, cr()), salvar="teste_y")
    for metodo in ("soft", "ponderado"):
        cr = Cronometro()
        sv, st = combinar(M, todas, metodo)
        avaliar_c(ctx, f"var__todos__{metodo}", sv, st,
                  meta_info("v2", "variantes", metodo, "todos", todas, M, cr()), salvar="teste_y")


if __name__ == "__main__":
    main()
