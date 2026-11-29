"""MC846 — Análise de Sensibilidade, Calibração, Importância de Atributos e PDPs.
Fase 5 e Fase 6: Diagnóstico de Ensembles e Interpretabilidade.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import roc_auc_score

from src.models import RANDOM_STATE, get_model_pipeline

REPORTS_DIR = Path("reports")


def run_hyperparameter_sensitivity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Gera curvas de sensibilidade a hiperparâmetros-chave para RF e LightGBM."""
    print("  -> Executando análise de sensibilidade a hiperparâmetros...")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. n_estimators vs ROC-AUC (RF e LightGBM)
    n_estimators_list = [10, 25, 50, 100, 150, 200, 250, 300]
    rf_train_auc, rf_val_auc = [], []
    gb_train_auc, gb_val_auc = [], []

    for n in n_estimators_list:
        # RF com hiperparâmetros base
        rf = get_model_pipeline(
            "random_forest",
            n_estimators=n,
            max_depth=14,
            min_samples_leaf=10,
            max_features="sqrt",
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        rf_train_auc.append(roc_auc_score(y_train, rf.predict_proba(X_train)[:, 1]))
        rf_val_auc.append(roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1]))

        # LightGBM com hiperparâmetros base
        gb = get_model_pipeline(
            "gradient_boosting",
            n_estimators=n,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            subsample=0.8,
            n_jobs=-1,
        )
        gb.fit(X_train, y_train)
        gb_train_auc.append(roc_auc_score(y_train, gb.predict_proba(X_train)[:, 1]))
        gb_val_auc.append(roc_auc_score(y_val, gb.predict_proba(X_val)[:, 1]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=120)
    ax1.plot(n_estimators_list, rf_train_auc, "o-", label="Treino ROC-AUC", color="#2b5c8f")
    ax1.plot(n_estimators_list, rf_val_auc, "s-", label="Validação ROC-AUC", color="#e41a1c")
    ax1.set_title("Random Forest — Sensibilidade a n_estimators")
    ax1.set_xlabel("Número de Árvores (n_estimators)")
    ax1.set_ylabel("ROC-AUC")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(n_estimators_list, gb_train_auc, "o-", label="Treino ROC-AUC", color="#2b5c8f")
    ax2.plot(n_estimators_list, gb_val_auc, "s-", label="Validação ROC-AUC", color="#e41a1c")
    ax2.set_title("LightGBM — Sensibilidade a n_estimators")
    ax2.set_xlabel("Número de Estimadores (n_estimators)")
    ax2.set_ylabel("ROC-AUC")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(reports_dir / "05_sensitivity_n_estimators.png", bbox_inches="tight")
    plt.close(fig)

    # 2. max_depth vs ROC-AUC (RF e LightGBM)
    max_depth_list = [2, 3, 4, 5, 6, 8, 10, 14]
    rf_d_train, rf_d_val = [], []
    gb_d_train, gb_d_val = [], []

    for d in max_depth_list:
        rf = get_model_pipeline(
            "random_forest",
            n_estimators=100,
            max_depth=d,
            min_samples_leaf=10,
            max_features="sqrt",
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        rf_d_train.append(roc_auc_score(y_train, rf.predict_proba(X_train)[:, 1]))
        rf_d_val.append(roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1]))

        gb = get_model_pipeline(
            "gradient_boosting",
            n_estimators=100,
            learning_rate=0.05,
            max_depth=d,
            num_leaves=min(31, 2**d),
            subsample=0.8,
            n_jobs=-1,
        )
        gb.fit(X_train, y_train)
        gb_d_train.append(roc_auc_score(y_train, gb.predict_proba(X_train)[:, 1]))
        gb_d_val.append(roc_auc_score(y_val, gb.predict_proba(X_val)[:, 1]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=120)
    ax1.plot(max_depth_list, rf_d_train, "o-", label="Treino ROC-AUC", color="#2b5c8f")
    ax1.plot(max_depth_list, rf_d_val, "s-", label="Validação ROC-AUC", color="#e41a1c")
    ax1.set_title("Random Forest — Efeito da Profundidade (max_depth)")
    ax1.set_xlabel("Profundidade Máxima (max_depth)")
    ax1.set_ylabel("ROC-AUC")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(max_depth_list, gb_d_train, "o-", label="Treino ROC-AUC", color="#2b5c8f")
    ax2.plot(max_depth_list, gb_d_val, "s-", label="Validação ROC-AUC", color="#e41a1c")
    ax2.set_title("LightGBM — Efeito da Profundidade (max_depth)")
    ax2.set_xlabel("Profundidade Máxima (max_depth)")
    ax2.set_ylabel("ROC-AUC")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(reports_dir / "05_sensitivity_max_depth.png", bbox_inches="tight")
    plt.close(fig)

    # 3. learning_rate vs ROC-AUC (apenas LightGBM)
    lr_list = [0.005, 0.01, 0.03, 0.05, 0.1, 0.2]
    gb_lr_train, gb_lr_val = [], []

    for lr in lr_list:
        gb = get_model_pipeline(
            "gradient_boosting",
            n_estimators=150,
            learning_rate=lr,
            max_depth=4,
            num_leaves=15,
            subsample=0.8,
            n_jobs=-1,
        )
        gb.fit(X_train, y_train)
        gb_lr_train.append(roc_auc_score(y_train, gb.predict_proba(X_train)[:, 1]))
        gb_lr_val.append(roc_auc_score(y_val, gb.predict_proba(X_val)[:, 1]))

    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    ax.plot(lr_list, gb_lr_train, "o-", label="Treino ROC-AUC", color="#2b5c8f")
    ax.plot(lr_list, gb_lr_val, "s-", label="Validação ROC-AUC", color="#e41a1c")
    ax.set_title("LightGBM — Sensibilidade à Taxa de Aprendizado (learning_rate)")
    ax.set_xlabel("Learning Rate (η)")
    ax.set_ylabel("ROC-AUC")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(reports_dir / "05_sensitivity_learning_rate.png", bbox_inches="tight")
    plt.close(fig)


def run_feature_importance_and_pdp(
    best_models: dict[str, Any],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    feature_names: list[str],
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Gera gráficos de importância de features (MDI e MDA) e Partial Dependence Plots."""
    print("  -> Executando Feature Importance (MDI/MDA) e PDPs...")
    reports_dir.mkdir(parents=True, exist_ok=True)

    lgb_pipeline = best_models["gradient_boosting"]
    rf_pipeline = best_models["random_forest"]

    # 1. MDI para LightGBM e RF
    lgb_clf = lgb_pipeline.named_steps["classifier"]
    rf_clf = rf_pipeline.named_steps["classifier"]

    # MDI LightGBM
    mdi_lgb = lgb_clf.feature_importances_
    # O SimpleImputer adiciona indicadores se houver missings; pegamos os nomes ajustados
    n_feats = len(mdi_lgb)
    cols = feature_names if len(feature_names) == n_feats else [f"f_{i}" for i in range(n_feats)]
    
    idx_lgb = np.argsort(mdi_lgb)
    fig, ax = plt.subplots(figsize=(9, 6), dpi=120)
    ax.barh(np.array(cols)[idx_lgb], mdi_lgb[idx_lgb], color="#2b5c8f")
    ax.set_title("LightGBM — Importância por Impureza (MDI / Split Count)")
    ax.set_xlabel("Importância MDI")
    plt.tight_layout()
    fig.savefig(reports_dir / "05_feature_importance_mdi_lgbm.png", bbox_inches="tight")
    plt.close(fig)

    # MDI RF
    mdi_rf = rf_clf.feature_importances_
    idx_rf = np.argsort(mdi_rf)
    fig, ax = plt.subplots(figsize=(9, 6), dpi=120)
    ax.barh(np.array(cols)[idx_rf], mdi_rf[idx_rf], color="#4daf4a")
    ax.set_title("Random Forest — Importância por Impureza de Gini (MDI)")
    ax.set_xlabel("Importância MDI")
    plt.tight_layout()
    fig.savefig(reports_dir / "05_feature_importance_mdi_rf.png", bbox_inches="tight")
    plt.close(fig)

    # 2. MDA (Permutação) no conjunto de validação para LightGBM
    perm_lgb = permutation_importance(
        lgb_pipeline,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    idx_perm = np.argsort(perm_lgb.importances_mean)
    fig, ax = plt.subplots(figsize=(9, 6), dpi=120)
    ax.barh(
        np.array(X_val.columns)[idx_perm],
        perm_lgb.importances_mean[idx_perm],
        xerr=perm_lgb.importances_std[idx_perm],
        color="#e41a1c",
    )
    ax.set_title("LightGBM — Importância por Permutação (MDA out-of-sample)")
    ax.set_xlabel("Queda Média de ROC-AUC")
    plt.tight_layout()
    fig.savefig(reports_dir / "05_feature_importance_mda_lgbm.png", bbox_inches="tight")
    plt.close(fig)

    # 3. PDPs para as 2 features com maior MDA
    top2_idx = idx_perm[-2:][::-1]
    top2_features = [X_val.columns[i] for i in top2_idx]

    fig, ax = plt.subplots(figsize=(12, 5), dpi=120)
    PartialDependenceDisplay.from_estimator(
        lgb_pipeline,
        X_val,
        features=top2_features,
        grid_resolution=30,
        ax=ax,
    )
    fig.suptitle("Partial Dependence Plots (PDP) — Top 2 Atributos Mais Importantes (LightGBM)", fontsize=12)
    plt.tight_layout()
    fig.savefig(reports_dir / "05_pdp_top2_features.png", bbox_inches="tight")
    plt.close(fig)


def run_reliability_diagram(
    best_models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Gera curva de calibração (Reliability Diagram) para LightGBM e Random Forest."""
    print("  -> Executando curva de calibração (Reliability Diagram)...")
    reports_dir.mkdir(parents=True, exist_ok=True)

    rf_pipe = best_models["random_forest"]
    gb_pipe = best_models["gradient_boosting"]

    p_rf = rf_pipe.predict_proba(X_test)[:, 1]
    p_gb = gb_pipe.predict_proba(X_test)[:, 1]

    rf_prob_true, rf_prob_pred = calibration_curve(y_test, p_rf, n_bins=10)
    gb_prob_true, gb_prob_pred = calibration_curve(y_test, p_gb, n_bins=10)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=120)
    ax.plot([0, 1], [0, 1], "k--", label="Perfeitamente Calibrado")
    ax.plot(rf_prob_pred, rf_prob_true, "s-", color="#4daf4a", label="Random Forest")
    ax.plot(gb_prob_pred, gb_prob_true, "o-", color="#e41a1c", label="Gradient Boosting (LightGBM)")

    ax.set_xlabel("Probabilidade Média Prevista")
    ax.set_ylabel("Frequência Observada (Fração de Positivos)")
    ax.set_title("Diagrama de Calibração (Reliability Diagram) — Teste", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(reports_dir / "05_reliability_diagram.png", bbox_inches="tight")
    plt.close(fig)
