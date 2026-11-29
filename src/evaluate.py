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
) -> tuple[Pipeline, dict[str, Any], float, float]:
    """Executa busca sistemática de hiperparâmetros via RandomizedSearchCV com 5-Fold Stratified.

    Utiliza n_jobs=1 no RandomizedSearchCV para evitar sobrecarga de threads aninhadas
    com os estimadores paralelos (RandomForest e LightGBM).

    Retorna:
      (best_estimator, best_params, best_cv_roc_auc, search_duration_seconds)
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
    bayes_threshold: float = 0.0909,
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

    y_test_arr = np.asarray(y_test)
    y_pred_bayes = (p_test >= bayes_threshold).astype(int)
    recall_bayes = float(recall_score(y_test_arr, y_pred_bayes, zero_division=0))
    prec_bayes = float(precision_score(y_test_arr, y_pred_bayes, zero_division=0))
    f1_bayes = float(f1_score(y_test_arr, y_pred_bayes, zero_division=0))

    y_pred_naive = (p_test >= 0.5).astype(int)
    recall_naive = float(recall_score(y_test_arr, y_pred_naive, zero_division=0))
    prec_naive = float(precision_score(y_test_arr, y_pred_naive, zero_division=0))
    f1_naive = float(f1_score(y_test_arr, y_pred_naive, zero_division=0))

    return {
        "model_name": model_name,
        "train_roc_auc": train_auc,
        "val_roc_auc": val_auc,
        "test_roc_auc": test_auc,
        "test_pr_auc": test_pr_auc,
        "test_brier_score": test_brier,
        "overfit_gap": overfit_gap,
        "recall_bayes_opt": recall_bayes,
        "precision_bayes_opt": prec_bayes,
        "f1_bayes_opt": f1_bayes,
        "recall_naive_05": recall_naive,
        "precision_naive_05": prec_naive,
        "f1_naive_05": f1_naive,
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
            "Sensibilidade (τ* Bayes)": f"{ev['recall_bayes_opt']*100:.1f}%",
            "Precisão (τ* Bayes)": f"{ev['precision_bayes_opt']*100:.1f}%",
            "Sensibilidade (τ=0.50)": f"{ev['recall_naive_05']*100:.1f}%",
        })
    df = pd.DataFrame(rows)
    return df.sort_values(by="Teste ROC-AUC", ascending=False).reset_index(drop=True)
