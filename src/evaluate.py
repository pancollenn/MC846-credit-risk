"""Módulo de avaliação de modelos, métricas, bootstrap, decomposição viés-variância e calibração.

MC846 — Aprendizado de Máquina Supervisionado (IC-UNICAMP)
Fase 4 e Fase 5: Protocolo Experimental, Otimização e Decomposição de Erro

Métricas Implementadas:
  - ROC-AUC (Área sob a Curva ROC)
  - PR-AUC (Average Precision / Área sob Precision-Recall)
  - Brier Score (Calibração probabilística / Erro quadrático médio de probabilidades)
  - ECE (Expected Calibration Error)
  - Log-Loss (Entropia Cruzada Binária)
  - Métricas pontuais no limiar ótimo de Bayes (Sensibilidade, Precisão, F1-Score, Custo)
  - Decomposição empírica Viés² + Variância via reamostragem bootstrap
  - Calibração pós-ajuste (Platt Scaling / Sigmoid e Regressão Isotônica)
"""

from __future__ import annotations

import time
from typing import Any
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

RANDOM_STATE: int = 42


def compute_ece(
    y_true: np.ndarray | pd.Series,
    y_pred_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Calcula o Expected Calibration Error (ECE) ponderado pelo suporte de cada faixa."""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_pred_proba)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p_arr, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    n_total = len(y_arr)
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(y_arr[mask]))
            conf = float(np.mean(p_arr[mask]))
            ece += (count / n_total) * abs(acc - conf)
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Calcula conjunto abrangente de métricas para classificação binária de crédito."""
    y_true_arr = np.asarray(y_true)
    y_pred_bin = (y_pred_proba >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true_arr, y_pred_proba)),
        "pr_auc": float(average_precision_score(y_true_arr, y_pred_proba)),
        "brier_score": float(brier_score_loss(y_true_arr, y_pred_proba)),
        "ece": compute_ece(y_true_arr, y_pred_proba, n_bins=10),
        "log_loss": float(log_loss(y_true_arr, y_pred_proba)),
        "recall": float(recall_score(y_true_arr, y_pred_bin, zero_division=0)),
        "precision": float(precision_score(y_true_arr, y_pred_bin, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_bin, zero_division=0)),
    }


def tune_model_hyperparameters(
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]],
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    n_iter: int = 8,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
    n_jobs: int = 1,
) -> tuple[Pipeline, dict[str, Any], float, float, float]:
    """Executa busca sistemática de hiperparâmetros via RandomizedSearchCV com 5-Fold Stratified.

    Retorna:
      (best_estimator, best_params, best_cv_roc_auc, search_duration_seconds, refit_seconds)
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    total_combinations = 1
    for v in param_grid.values():
        total_combinations *= len(v)
    actual_iter = min(n_iter, total_combinations)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=actual_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
        refit=True,
        verbose=0,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    duration = time.time() - t0

    return (
        search.best_estimator_,
        search.best_params_,
        float(search.best_score_),
        float(duration),
        float(search.refit_time_),
    )


def decision_at_threshold(
    y_true: np.ndarray | pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    c_fp: float = 1.0,
    c_fn: float = 10.0,
) -> dict[str, Any]:
    """Avalia a perda empírica sob custos FP=1, FN=10 e acertos=0."""
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "cost_per_case": float((c_fp * fp + c_fn * fn) / len(y_true)),
    }


def evaluate_threshold_sweep(
    y_true: np.ndarray | pd.Series,
    probabilities: np.ndarray,
    c_fp: float = 1.0,
    c_fn: float = 10.0,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Varre limiares de decisão para traçar a curva empírica de custo operacional."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.55, 109)
    rows = [
        decision_at_threshold(y_true, probabilities, float(t), c_fp=c_fp, c_fn=c_fn)
        for t in thresholds
    ]
    return pd.DataFrame(rows)


def evaluate_fitted_model(
    model: Pipeline,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_val: pd.DataFrame | np.ndarray,
    y_val: pd.Series | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    model_name: str = "Modelo",
    bayes_threshold: float = 1 / 11,
) -> dict[str, Any]:
    """Avalia o modelo ajustado nos splits de Treino, Validação e Teste."""
    p_train = model.predict_proba(X_train)[:, 1]
    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    train_auc = float(roc_auc_score(y_train, p_train))
    val_auc = float(roc_auc_score(y_val, p_val))
    test_auc = float(roc_auc_score(y_test, p_test))
    test_pr_auc = float(average_precision_score(y_test, p_test))
    test_brier = float(brier_score_loss(y_test, p_test))
    test_ece = compute_ece(y_test, p_test, n_bins=10)
    test_log_loss = float(log_loss(y_test, p_test))

    overfit_gap = train_auc - val_auc

    return {
        "model_name": model_name,
        "train_roc_auc": train_auc,
        "val_roc_auc": val_auc,
        "test_roc_auc": test_auc,
        "test_pr_auc": test_pr_auc,
        "test_brier_score": test_brier,
        "test_ece": test_ece,
        "test_log_loss": test_log_loss,
        "overfit_gap": overfit_gap,
        "decision": [
            decision_at_threshold(y_test, p_test, threshold)
            for threshold in (0.5, bayes_threshold)
        ],
        "p_val": p_val,
        "p_test": p_test,
    }


def build_comparison_dataframe(evaluations: list[dict[str, Any]]) -> pd.DataFrame:
    """Gera DataFrame comparativo consolidado a partir das avaliações dos modelos."""
    rows = []
    for ev in evaluations:
        rows.append({
            "Modelo": ev["model_name"],
            "Treino ROC-AUC": round(ev["train_roc_auc"], 4),
            "Validação ROC-AUC": round(ev["val_roc_auc"], 4),
            "Teste ROC-AUC": round(ev["test_roc_auc"], 4),
            "Teste PR-AUC": round(ev["test_pr_auc"], 4),
            "Brier Score": round(ev["test_brier_score"], 4),
            "ECE": round(ev["test_ece"], 4),
            "Overfit Gap (Treino-Val)": round(ev["overfit_gap"], 4),
        })
    return pd.DataFrame(rows)


def bootstrap_comparison(
    evaluations: list[dict[str, Any]],
    y_test: np.ndarray | pd.Series,
    n_resamples: int = 1000,
) -> pd.DataFrame:
    """IC percentis de ROC-AUC, PR-AUC e diferenças pareadas por bootstrap estratificado."""
    y = np.asarray(y_test)
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    rng = np.random.default_rng(RANDOM_STATE)
    draws_auc = np.empty((n_resamples, len(evaluations)))
    draws_ap = np.empty((n_resamples, len(evaluations)))

    for r in range(n_resamples):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        y_b = y[indices]
        for i, evaluation in enumerate(evaluations):
            p_b = evaluation["p_test"][indices]
            draws_auc[r, i] = roc_auc_score(y_b, p_b)
            draws_ap[r, i] = average_precision_score(y_b, p_b)

    labels = [ev["model_name"] for ev in evaluations]
    points_auc = [ev["test_roc_auc"] for ev in evaluations]
    points_ap = [ev["test_pr_auc"] for ev in evaluations]
    rows = []

    def add_interval(metric_name: str, label: str, point: float, distribution: np.ndarray) -> None:
        lower, upper = np.percentile(distribution, [2.5, 97.5])
        rows.append({
            "métrica": metric_name,
            "comparação": label,
            "estimativa": float(point),
            "ic95_inf": float(lower),
            "ic95_sup": float(upper),
        })

    for i, label in enumerate(labels):
        add_interval("ROC-AUC", label, points_auc[i], draws_auc[:, i])
        add_interval("PR-AUC", label, points_ap[i], draws_ap[:, i])

    for boost_name, short_name in (("Gradient Boosting (LightGBM)", "LightGBM"), ("XGBoost", "XGBoost")):
        if boost_name in labels:
            b_idx = labels.index(boost_name)
            for comparator in ("Regressão Logística (L2)", "Regressão Logística", "Random Forest"):
                if comparator in labels:
                    j = labels.index(comparator)
                    add_interval(
                        "ROC-AUC",
                        f"{short_name} − {comparator}",
                        points_auc[b_idx] - points_auc[j],
                        draws_auc[:, b_idx] - draws_auc[:, j],
                    )
                    add_interval(
                        "PR-AUC",
                        f"{short_name} − {comparator}",
                        points_ap[b_idx] - points_ap[j],
                        draws_ap[:, b_idx] - draws_ap[:, j],
                    )
    if "Gradient Boosting (LightGBM)" in labels and "XGBoost" in labels:
        b_idx = labels.index("Gradient Boosting (LightGBM)")
        j = labels.index("XGBoost")
        add_interval(
            "ROC-AUC",
            "LightGBM − XGBoost",
            points_auc[b_idx] - points_auc[j],
            draws_auc[:, b_idx] - draws_auc[:, j],
        )
        add_interval(
            "PR-AUC",
            "LightGBM − XGBoost",
            points_ap[b_idx] - points_ap[j],
            draws_ap[:, b_idx] - draws_ap[:, j],
        )

    return pd.DataFrame(rows)


def compute_bias_variance_decomposition(
    models_to_test: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_bootstraps: int = 25,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Decomposição empírica do erro quadrático esperado das probabilidades estimadas:
      E[(y - f_hat(x))^2] = Bias^2 + Variância
    sobre B reamostragens bootstrap da partição de treino avaliadas na validação.
    """
    rng = np.random.default_rng(random_state)
    y_val_arr = np.asarray(y_val, dtype=float)
    n_train = len(X_train)
    n_val = len(X_val)
    rows = []

    for model_name, pipeline in models_to_test.items():
        preds = np.empty((n_bootstraps, n_val), dtype=float)
        for b in range(n_bootstraps):
            idx = rng.integers(0, n_train, size=n_train)
            X_boot = X_train.iloc[idx]
            y_boot = y_train.iloc[idx]
            model_b = clone(pipeline)
            model_b.fit(X_boot, y_boot)
            preds[b, :] = model_b.predict_proba(X_val)[:, 1]

        f_bar = np.mean(preds, axis=0)
        bias_sq = float(np.mean((y_val_arr - f_bar) ** 2))
        variance = float(np.mean(np.var(preds, axis=0, ddof=1)))
        total_mse = bias_sq + variance

        rows.append({
            "Modelo": model_name,
            "Bias2": bias_sq,
            "Variancia": variance,
            "MSE_Total": total_mse,
            "Pct_Bias2": (bias_sq / total_mse) * 100.0,
            "Pct_Variancia": (variance / total_mse) * 100.0,
        })

    return pd.DataFrame(rows)


def evaluate_post_hoc_calibration(
    models_dict: dict[str, Pipeline],
    display_names: dict[str, str],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    keys_to_calibrate: tuple[str, ...] = ("random_forest", "xgboost", "gradient_boosting"),
    bayes_threshold: float = 1 / 11,
) -> pd.DataFrame:
    """Ajusta calibração Sigmoid (Platt) e Isotônica na validação e avalia no teste."""
    rows = []
    for key in keys_to_calibrate:
        if key not in models_dict:
            continue
        pipe = models_dict[key]
        name = display_names.get(key, key)

        # 1. Sem calibração pós-ajuste
        p_raw = pipe.predict_proba(X_test)[:, 1]
        d_raw = decision_at_threshold(y_test, p_raw, bayes_threshold)
        rows.append({
            "Modelo": name,
            "Método": "Original (Sem pós-ajuste)",
            "ROC-AUC": float(roc_auc_score(y_test, p_raw)),
            "Brier Score": float(brier_score_loss(y_test, p_raw)),
            "ECE": compute_ece(y_test, p_raw),
            "Custo Bayes (1/11)": d_raw["cost_per_case"],
            "FN (1/11)": d_raw["fn"],
            "FP (1/11)": d_raw["fp"],
        })

        # 2. Sigmoid (Platt) e Isotônica ajustados exclusivamente na validação
        for method_key, method_label in (("sigmoid", "Platt Scaling (Sigmoid)"), ("isotonic", "Regressão Isotônica")):
            calibrator = CalibratedClassifierCV(FrozenEstimator(pipe), method=method_key)
            calibrator.fit(X_val, y_val)
            p_cal = calibrator.predict_proba(X_test)[:, 1]
            d_cal = decision_at_threshold(y_test, p_cal, bayes_threshold)
            rows.append({
                "Modelo": name,
                "Método": method_label,
                "ROC-AUC": float(roc_auc_score(y_test, p_cal)),
                "Brier Score": float(brier_score_loss(y_test, p_cal)),
                "ECE": compute_ece(y_test, p_cal),
                "Custo Bayes (1/11)": d_cal["cost_per_case"],
                "FN (1/11)": d_cal["fn"],
                "FP (1/11)": d_cal["fp"],
            })

    return pd.DataFrame(rows)
