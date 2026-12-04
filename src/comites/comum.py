"""
Infraestrutura comum dos comitês: contexto (rótulos, dias, grupos), avaliação
idêntica à da Etapa C, armazenamento dos scores e normalização por ECDF.

Diferenças em relação a `src/avaliacao.py`, todas para não sobrescrever nada:
  - escreve em `resultados_comites/` e `data_processed/scores_comites/`;
  - guarda também os scores de VALIDAÇÃO (o stacking e a votação ponderada
    precisam deles) e a PR-AUC na validação (usada para escolher membros);
  - recall@k por dia calculado com ordenação estável — reproduz exatamente
    `metrics.recall_at_k_per_day` (pandas `nlargest`, keep="first"), só que
    mais rápido; a equivalência é verificada em `verificar_equivalencia()`.
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score

from .. import config
from ..avaliacao import KS, RESULT_DIR, SCORES_DIR, limiar_f1
from ..dataset import ALVOS, dia_do_teste, load_base

RES_C = config.PROJ_DIR / "resultados_comites"
SCORES_C = config.PROCESSED_DIR / "scores_comites"
LOGS = config.PROJ_DIR / "logs"
J = len(ALVOS) - 1  # coluna do alvo principal (próximas 24h)


def sig(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))).astype(np.float32)


class Ctx:
    """Tudo o que a avaliação precisa, carregado uma única vez."""

    def __init__(self):
        RES_C.mkdir(exist_ok=True)
        SCORES_C.mkdir(exist_ok=True)
        self.b = load_base()
        self.av, self.tv = self.b.idx["validacao"]
        self.at, self.tt = self.b.idx["teste"]
        self.yv = self.b.Y[self.av, self.tv]
        self.yt = self.b.Y[self.at, self.tt]
        dia = dia_do_teste(self.tt)
        self.grupos_dia = [np.nonzero(dia == d)[0] for d in np.unique(dia)]
        fo = np.zeros(self.b.Y.shape[:2], bool)
        fo[:, 1:] = self.b.Y[:, :-1, 0] == 1           # fan-out na janela t <=> y_h1(t-1)
        self.ja = np.maximum.accumulate(fo, axis=1)[self.at, self.tt]

    def topk_por_dia(self, s: np.ndarray, k: int) -> np.ndarray:
        """Índices dos k maiores scores de cada dia (empate: ordem original, como o nlargest)."""
        sel = [g[np.argsort(-s[g], kind="stable")[:k]] for g in self.grupos_dia]
        return np.concatenate(sel)

    def recall_k(self, y: np.ndarray, s: np.ndarray, k: int) -> float:
        tot = y.sum()
        return float(y[self.topk_por_dia(s, k)].sum() / tot) if tot else float("nan")


def avaliar_c(ctx: Ctx, tag: str, s_val: np.ndarray, s_test: np.ndarray, meta: dict,
              salvar: str = "tudo") -> dict:
    """
    Mesmas métricas da Etapa C (alvo y: PR-AUC, recall@k/dia, F1 e acurácia
    balanceada no limiar que maximiza o F1 NA VALIDAÇÃO; PR-AUC e recall@50 por
    horizonte), mais PR-AUC na validação e a divisão início × em andamento.

    salvar: "tudo" (val + teste, 5 saídas — membros de comitês), "teste_y"
    (só a coluna y do teste — para o bootstrap) ou "nada".
    """
    yv, yt = ctx.yv, ctx.yt
    thr = limiar_f1(yv[:, J], s_val[:, J])
    pred = s_test[:, J] >= thr
    res = {"tag": tag, **meta,
           "pr_auc_val": float(average_precision_score(yv[:, J], s_val[:, J])),
           "pr_auc": float(average_precision_score(yt[:, J], s_test[:, J])),
           "f1": float(f1_score(yt[:, J], pred, zero_division=0)),
           "acc_balanceada": float(balanced_accuracy_score(yt[:, J], pred)),
           "limiar_val": thr, "alertas_no_limiar": int(pred.sum())}
    for k in KS:
        res[f"recall@{k}"] = ctx.recall_k(yt[:, J], s_test[:, J], k)
    res["horizonte"] = {alvo: {"pr_auc": float(average_precision_score(yt[:, i], s_test[:, i])),
                               "recall@50": ctx.recall_k(yt[:, i], s_test[:, i], 50)}
                        for i, alvo in enumerate(ALVOS[:-1])}
    top = ctx.topk_por_dia(s_test[:, J], 50)
    y = yt[:, J] == 1
    res["em_andamento"] = [int((y[top] & ctx.ja[top]).sum()), int((y & ctx.ja).sum())]
    res["inicio"] = [int((y[top] & ~ctx.ja[top]).sum()), int((y & ~ctx.ja).sum())]
    (RES_C / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    if salvar == "tudo":
        np.save(SCORES_C / f"{tag}__val.npy", s_val.astype(np.float32))
        np.save(SCORES_C / f"{tag}__test.npy", s_test.astype(np.float32))
    elif salvar == "teste_y":
        np.save(SCORES_C / f"{tag}__test_y.npy", s_test[:, J].astype(np.float32))
    print(f"[{tag}] PR-AUC val={res['pr_auc_val']:.4f} teste={res['pr_auc']:.4f} "
          f"R@10={res['recall@10']:.3f} R@20={res['recall@20']:.3f} R@50={res['recall@50']:.3f} "
          f"F1={res['f1']:.3f} AccBal={res['acc_balanceada']:.3f} início={res['inicio'][0]}/{res['inicio'][1]}",
          flush=True)
    return res


def carregar_scores(tag: str) -> tuple[np.ndarray, np.ndarray]:
    return np.load(SCORES_C / f"{tag}__val.npy"), np.load(SCORES_C / f"{tag}__test.npy")


def carregar_json(tag: str) -> dict:
    return json.loads((RES_C / f"{tag}.json").read_text())


def ecdf(s_val: np.ndarray, s_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Leva os scores de cada saída para [0, 1] com a função de distribuição
    empírica DA VALIDAÇÃO (o teste só recebe a transformação). Deixa modelos
    com escalas diferentes (margem do XGBoost, logit das redes, probabilidade
    da árvore) comparáveis sem olhar o teste.
    """
    pv = np.empty_like(s_val, dtype=np.float32)
    pt = np.empty_like(s_test, dtype=np.float32)
    for j in range(s_val.shape[1]):
        ordem = np.sort(s_val[:, j])
        pv[:, j] = np.searchsorted(ordem, s_val[:, j], side="right") / len(ordem)
        pt[:, j] = np.searchsorted(ordem, s_test[:, j], side="right") / len(ordem)
    return pv, pt


class Cronometro:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self) -> float:
        return round(time.time() - self.t0, 1)


def verificar_equivalencia(ctx: Ctx, nome: str = "xgboost__bruto"):
    """recall@k e PR-AUC daqui == os da Etapa C para um score já salvo."""
    s = np.load(SCORES_DIR / f"{nome}.npy")
    ref = json.loads((RESULT_DIR / f"{nome}.json").read_text())
    for k in KS:
        a, b = ctx.recall_k(ctx.yt[:, J], s[:, J], k), ref[f"recall@{k}"]
        assert abs(a - b) < 1e-9, (k, a, b)
    assert abs(average_precision_score(ctx.yt[:, J], s[:, J]) - ref["pr_auc"]) < 1e-9
    print(f"equivalência com a Etapa C verificada em {nome}", flush=True)
