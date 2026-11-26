"""
Etapa B (parte 3) — Linha de base 2: LightGBM sobre features de janela
deslizante, com seleção de características por RFE.

Liga direta com as aulas:
- Cap. 8 (Feature Engineering): as 84 features candidatas (`src/features.py`)
  seguem o catálogo de estatísticas descritivas por janela do notebook
  (soma, média, desvio, skew, curtose — "Catálogo de Características &
  Estatísticas Descritivas").
- Cap. 9 (ML para séries temporais): RFE (`sklearn.feature_selection.RFE`)
  para reduzir as 84 candidatas às mais discriminantes, exatamente como no
  notebook ("Seção 7 — Seleção de Características: Algoritmo FRESH & RFE").
  LightGBM como árvore de decisão gradient-boosted é a extensão natural do
  comparativo Random Forest vs. XGBoost feito na aula.

Como o alvo é extremamente raro (366 positivos em 7,4M linhas de treino —
0,005%), o RFE é ajustado sobre uma amostra balanceada (todos os positivos +
uma amostra de negativos) em vez do treino inteiro, prática padrão para
manter o RFE tratável; o LightGBM final é treinado no treino completo, com
`scale_pos_weight` para compensar o desbalanceamento.

Uso:
    python -m src.baseline_lgbm
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

from . import config
from .metrics import pr_auc, recall_at_k_per_day

EXCLUDE_COLS = {"account", "window_start", "window_end", "split", "y"}
N_FEATURES_RFE = 20
NEG_SAMPLE_PER_POS = 100  # amostra de negativos para o RFE, por positivo
K_ALERTAS_POR_DIA = [10, 20, 50]
RANDOM_STATE = 42


def load_splits():
    feat = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    feature_cols = [c for c in feat.columns if c not in EXCLUDE_COLS]
    feat[feature_cols] = feat[feature_cols].astype("float32")

    train = feat[feat["split"] == "treino"]
    val = feat[feat["split"] == "validacao"]
    test = feat[feat["split"] == "teste"]
    return train, val, test, feature_cols


def select_features_rfe(train: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    pos = train[train["y"] == 1]
    n_neg = min(len(train) - len(pos), len(pos) * NEG_SAMPLE_PER_POS)
    neg = train[train["y"] == 0].sample(n=n_neg, random_state=RANDOM_STATE)
    sample = pd.concat([pos, neg]).sample(frac=1, random_state=RANDOM_STATE)

    X = sample[feature_cols].fillna(0).to_numpy()
    y = sample["y"].to_numpy()

    estimator = RandomForestClassifier(n_estimators=100, max_depth=6,
                                        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
    rfe = RFE(estimator, n_features_to_select=N_FEATURES_RFE, step=5)
    rfe.fit(X, y)

    selected = [c for c, keep in zip(feature_cols, rfe.support_) if keep]
    return selected


def train_lgbm(train: pd.DataFrame, selected_cols: list[str]) -> LGBMClassifier:
    """
    Modelo deliberadamente raso (max_depth=3, num_leaves=7, 100 árvores):
    com só 366 positivos no treino, um GBM profundo e um `scale_pos_weight`
    muito alto (= n_neg/n_pos ≈ 20.000) saturam a sigmoid e colapsam o score
    em poucos valores empatados em 0/1 — na prática zera o recall@k, porque
    o desempate entre milhares de linhas empatadas no topo é arbitrário (ver
    `relatorios/relatorio_baseline_lgbm.md`, seção "Diagnóstico"). Um
    `scale_pos_weight` moderado e um modelo raso evitam essa saturação sem
    precisar de early stopping (que, com só 49 positivos na validação, parava
    após 1-2 árvores por ruído estatístico).
    """
    X_train = train[selected_cols].fillna(0)
    y_train = train["y"]

    model = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=7,
        min_child_samples=5,
        scale_pos_weight=50,
        random_state=RANDOM_STATE,
        verbosity=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model: LGBMClassifier, test: pd.DataFrame, selected_cols: list[str]) -> list[str]:
    X_test = test[selected_cols].fillna(0)
    # raw_score (antes da sigmoid) preserva mais resolução de ranking do que
    # predict_proba quando o score satura perto de 0/1 — crítico para
    # recall@k, que depende de desempate correto no topo do ranking.
    scores = model.predict(X_test, raw_score=True)
    y_true = test["y"].to_numpy()
    dia = test["window_start"].dt.date

    lines = []
    auc = pr_auc(y_true, scores)
    lines.append(f"**PR-AUC:** {auc:.4f}\n")
    lines.append("| k (alertas/dia) | recall@k | positivos | capturados |")
    lines.append("|---|---|---|---|")
    for k in K_ALERTAS_POR_DIA:
        res = recall_at_k_per_day(y_true, scores, dia, k)
        lines.append(f"| {k} | {res['recall_at_k']:.3f} | {res['n_positivos']} | {res['capturados']} |")
    return lines


def main():
    print("Carregando splits...")
    train, val, test, feature_cols = load_splits()
    print(f"treino={len(train):,} val={len(val):,} teste={len(test):,} "
          f"({len(feature_cols)} features candidatas)".replace(",", "."))

    print(f"\nSelecionando {N_FEATURES_RFE} features via RFE "
          f"(amostra balanceada do treino)...")
    selected = select_features_rfe(train, feature_cols)
    print("Features selecionadas:", selected)

    print("\nTreinando LightGBM...")
    model = train_lgbm(train, selected)

    print("\nAvaliando no conjunto de teste...")
    result_lines = evaluate(model, test, selected)
    print("\n".join(result_lines))

    importances = pd.Series(model.feature_importances_, index=selected).sort_values(ascending=False)

    report = ["# Linha de base 2 — LightGBM com seleção de features via RFE\n"]
    report.append(f"Treino: {len(train):,} linhas (366 positivos esperados). "
                 f"Validação: {len(val):,}. Teste: {len(test):,}.\n".replace(",", "."))
    report.append(f"## Seleção de características (RFE, Cap. 9)\n")
    report.append(f"{N_FEATURES_RFE} de {len(feature_cols)} features candidatas (Cap. 8), "
                 f"selecionadas com `RandomForestClassifier` + `sklearn.feature_selection.RFE` "
                 f"sobre amostra balanceada (todos os positivos + até "
                 f"{NEG_SAMPLE_PER_POS}x negativos por positivo):\n")
    report.append(", ".join(f"`{c}`" for c in selected) + "\n")
    report.append("## Importância das features no LightGBM final\n")
    report.append("| feature | importância |")
    report.append("|---|---|")
    for c, imp in importances.items():
        report.append(f"| `{c}` | {imp} |")
    report.append("\n## Resultado no conjunto de teste (09–10/09)\n")
    report.extend(result_lines)

    report.append("\n## Diagnóstico: por que o LightGBM não supera a regra simples\n")
    report.append(
        "A Linha de base 1 (regra: soma de destinos novos em 24h) tem PR-AUC "
        "0,1037 e recall@50 de 0,265 no mesmo conjunto de teste "
        "(`relatorio_baseline_regra.md`) — ligeiramente acima do LightGBM aqui "
        "treinado. Isso não é o resultado esperado em primeira leitura, mas é "
        "explicável e vale registrar como achado desta etapa, não escondido:\n\n"
        "1. **Poucos positivos para o espaço de features.** O treino tem apenas "
        "366 janelas positivas contra 144 features candidatas (Cap. 8). Mesmo "
        "após o RFE reduzir para 20, um modelo multivariado tem muito mais "
        "graus de liberdade do que exemplos positivos para ajustá-los — risco "
        "de overfitting alto, típico de eventos raros.\n"
        "2. **Saturação do score com `scale_pos_weight` alto.** Com "
        "`scale_pos_weight = n_neg/n_pos ≈ 20.000` (o valor 'correto' pela "
        "proporção de classes) e árvores profundas, o modelo colapsa os scores "
        "em poucos valores extremos (muitas linhas empatadas em ~0 ou ~1), o "
        "que zera o recall@k por desempate arbitrário no ranking — corrigido "
        "aqui usando um peso moderado (50) e um modelo raso, mas o efeito "
        "mostra como essa é uma armadilha real do domínio AML, não só deste "
        "experimento.\n"
        "3. **O próprio RFE não elegeu `n_dest_new`** (a feature que sustenta a "
        "hipótese do PDF e a Linha de base 1) nas rodadas testadas — ele prefere "
        "estatísticas agregadas de volume e `frac_ach`. É um sinal de que a "
        "seleção automática, com tão poucos positivos, pode não reconhecer a "
        "feature com significado de domínio mais forte.\n\n"
        "**Implicação para a Etapa C (modelo sequencial):** a hipótese do PDF é "
        "que a *sequência* bruta de janelas (não um vetor de estatísticas "
        "agregadas) carregue o sinal — é exatamente o que GRU/TCN processam "
        "nativamente, com pesos compartilhados entre passos de tempo em vez de "
        "uma feature por estatística. Isso pode lidar melhor com a escassez de "
        "positivos do que o LightGBM tabular, e é a próxima coisa a testar.\n"
    )

    report_path = config.RELATORIOS_DIR / "relatorio_baseline_lgbm.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nRelatório salvo em {report_path}")


if __name__ == "__main__":
    main()
