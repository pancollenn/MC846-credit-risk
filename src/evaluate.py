"""Módulo de avaliação de modelos, métricas e afinação de hiperparâmetros.

MC846 — Aprendizado de Máquina Supervisionado (IC-UNICAMP)
Fase 4 e Fase 5: Protocolo Experimental, Otimização e Decomposição de Erro

Métricas Implementadas:
  - ROC-AUC (Área sob a Curva ROC)
  - PR-AUC (Average Precision / Área sob Precision-Recall)
  - Brier Score (Calibração probabilística / Erro quadrático médio de probabilidades)
  - Log-Loss (Entropia Cruzada Binária)
  - Métricas pontuais no limiar ótimo de Bayes (Sensibilidade, Precisão, F1-Score)
"""

from __future__ import annotations

import time
from typing import Any
import numpy as np
import pandas as pd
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


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Calcula conjunto abrangente de métricas para classificação binária de crédito.

    Retorna:
      - roc_auc: Mede capacidade de ordenação contínua de risco (invariante ao corte)
      - pr_auc: Área sob Precision-Recall (sensível à classe minoritária)
      - brier_score: Medida de calibração probabilística (quanto menor, mais calibrado)
      - log_loss: Perda logística estrita
      - precision, recall, f1: Métricas pontuais avaliadas no limiar 'threshold'
    """
    y_true_arr = np.asarray(y_true)
    y_pred_bin = (y_pred_proba >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true_arr, y_pred_proba)),
        "pr_auc": float(average_precision_score(y_true_arr, y_pred_proba)),
        "brier_score": float(brier_score_loss(y_true_arr, y_pred_proba)),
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

    Utiliza n_jobs=1 no RandomizedSearchCV para evitar sobrecarga de threads aninhadas
    com os estimadores paralelos (RandomForest e LightGBM).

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
    """Avalia o modelo ajustado nos splits de Treino, Validação e Teste.

    Calcula métricas no limiar padrão (0.50) e no limiar ótimo de Bayes (0.0909).
    """
    p_train = model.predict_proba(X_train)[:, 1]
    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    train_auc = float(roc_auc_score(y_train, p_train))
    val_auc = float(roc_auc_score(y_val, p_val))
    test_auc = float(roc_auc_score(y_test, p_test))
    test_pr_auc = float(average_precision_score(y_test, p_test))
    test_brier = float(brier_score_loss(y_test, p_test))

    overfit_gap = train_auc - val_auc

    return {
        "model_name": model_name,
        "train_roc_auc": train_auc,
        "val_roc_auc": val_auc,
        "test_roc_auc": test_auc,
        "test_pr_auc": test_pr_auc,
        "test_brier_score": test_brier,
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
            "Overfit Gap (Treino-Val)": round(ev["overfit_gap"], 4),
        })
    df = pd.DataFrame(rows)
    return df



def decision_at_threshold(y_true, probabilities, threshold):
    """Avalia a perda empírica sob custos FP=1, FN=10 e acertos=0."""
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "recall": recall_score(y_true, predicted, zero_division=0),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "cost_per_case": (fp + 10 * fn) / len(y_true),
    }


def bootstrap_comparison(evaluations, y_test, n_resamples=1000):
    """IC percentis de ROC-AUC e diferenças, com reamostragem estratificada pareada."""
    y = np.asarray(y_test)
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    rng = np.random.default_rng(RANDOM_STATE)
    draws = np.empty((n_resamples, len(evaluations)))
    for draw in draws:
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        for i, evaluation in enumerate(evaluations):
            draw[i] = roc_auc_score(y[indices], evaluation["p_test"][indices])

    labels = [ev["model_name"] for ev in evaluations]
    points = [ev["test_roc_auc"] for ev in evaluations]
    rows = []

    def add_interval(label, point, distribution):
        lower, upper = np.percentile(distribution, [2.5, 97.5])
        rows.append({"comparação": label, "estimativa": point, "ic95_inf": lower, "ic95_sup": upper})

    for i, label in enumerate(labels):
        add_interval(label, points[i], draws[:, i])
    boosting = labels.index("Gradient Boosting (LightGBM)")
    for comparator in ("Regressão Logística", "Random Forest"):
        j = labels.index(comparator)
        add_interval(f"LightGBM − {comparator}", points[boosting] - points[j], draws[:, boosting] - draws[:, j])
    return pd.DataFrame(rows)
