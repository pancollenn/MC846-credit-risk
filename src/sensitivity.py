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
from sklearn.inspection import permutation_importance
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
        )
        rf.fit(X_train, y_train)
        rf_d_train.append(roc_auc_score(y_train, rf.predict_proba(X_train)[:, 1]))
        rf_d_val.append(roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1]))

        gb = get_model_pipeline(
            "gradient_boosting",
            n_estimators=100,
            learning_rate=0.05,
            max_depth=d,
            num_leaves=31,
            subsample=0.8,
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


ATTRIBUTE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "Uso do rotativo",
    "NumberOfTime30-59DaysPastDueNotWorse": "Atrasos de 30–59 dias",
    "NumberOfTimes90DaysLate": "Atrasos de 90+ dias",
    "NumberOfTime60-89DaysPastDueNotWorse": "Atrasos de 60–89 dias",
    "DebtRatio": "Endividamento",
    "age": "Idade",
    "MonthlyIncome": "Renda mensal",
    "NumberOfOpenCreditLinesAndLoans": "Crédito em aberto",
    "NumberRealEstateLoansOrLines": "Crédito imobiliário",
    "NumberOfDependents": "Dependentes",
}


def plot_importance(
    values: pd.Series,
    label: str,
    path: Path,
    std: pd.Series | None = None,
) -> None:
    """Plota os seis primeiros atributos do ranking, mantendo o CSV completo."""
    top = values.head(6)
    names = []
    for column in top.index:
        raw_name = column.removeprefix("missingindicator_")
        display_name = ATTRIBUTE_LABELS.get(raw_name, raw_name)
        names.append(f"Ausência: {display_name}" if raw_name != column else display_name)
    fig, ax = plt.subplots(figsize=(4, 2.15), dpi=200)
    error = std.loc[top.index] if std is not None else None
    ax.barh(names, top, xerr=error, color="#2b5c8f")
    ax.invert_yaxis()
    ax.tick_params(labelsize=8)
    ax.set_xlabel(label, fontsize=8)
    fig.tight_layout(pad=0.5)
    fig.savefig(path)
    plt.close(fig)


def run_feature_importance_and_pdp(
    best_models: dict[str, Any],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    champion: str,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Compara rankings na validação e calcula PDPs na escala de probabilidade."""
    models_to_inspect = dict.fromkeys(("random_forest", "gradient_boosting", champion))
    reference = X_val.sample(n=min(len(X_val), 2000), random_state=RANDOM_STATE)
    logistic = best_models["logistic_regression"]
    pd.Series(
        logistic.named_steps["classifier"].coef_[0],
        index=logistic.named_steps["imputer"].get_feature_names_out(),
        name="coeficiente",
    ).sort_values(key=abs, ascending=False).to_csv(
        reports_dir / "05_logistic_coefficients.csv", index_label="atributo"
    )

    for key in models_to_inspect:
        pipeline = best_models[key]
        classifier = pipeline.named_steps["classifier"]
        permutation = permutation_importance(
            pipeline, X_val, y_val, scoring="roc_auc",
            n_repeats=10, random_state=RANDOM_STATE,
        )
        ranking = pd.DataFrame({
            "atributo": X_val.columns,
            "queda_auc": permutation.importances_mean,
            "desvio": permutation.importances_std,
        }).sort_values("queda_auc", ascending=False)
        ranking.to_csv(reports_dir / f"05_permutation_{key}.csv", index=False)

        by_attribute = ranking.set_index("atributo")
        plot_importance(
            by_attribute["queda_auc"], "Queda de ROC-AUC na validação",
            reports_dir / f"05_permutation_{key}.png", by_attribute["desvio"],
        )

        if key in ("random_forest", "gradient_boosting", "decision_tree"):
            if key == "gradient_boosting":
                values = classifier.booster_.feature_importance(importance_type="gain")
                label = "Ganho acumulado (LightGBM)"
            else:
                values = classifier.feature_importances_
                label = "Redução média de impureza"
            importance = pd.Series(
                values,
                index=pipeline.named_steps["imputer"].get_feature_names_out(),
                name="importância",
            ).sort_values(ascending=False)
            importance.to_csv(reports_dir / f"05_internal_{key}.csv", index_label="atributo")
            plot_importance(importance, label, reports_dir / f"05_internal_{key}.png")

        if key == champion:
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), dpi=150)
            curves = []
            for ax, feature in zip(axes, ranking["atributo"].head(2)):
                observed = X_val[feature].dropna()
                unique = np.sort(observed.unique())
                grid = unique if len(unique) <= 20 else np.unique(
                    observed.quantile(np.linspace(0.01, 0.99, 30))
                )
                probabilities = [
                    pipeline.predict_proba(reference.assign(**{feature: value}))[:, 1].mean()
                    for value in grid
                ]
                curves.append(pd.DataFrame({
                    "atributo": feature, "valor": grid, "probabilidade_media": probabilities,
                }))
                ax.plot(grid, probabilities, "o-", color="#2b5c8f", markersize=3)
                ax.set_xlabel(feature)
                ax.set_ylabel("Probabilidade média prevista")
            fig.tight_layout()
            fig.savefig(reports_dir / "05_pdp_top2_features.png")
            plt.close(fig)
            pd.concat(curves).to_csv(reports_dir / "05_pdp_top2_features.csv", index=False)


def run_reliability_diagram(
    best_models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    champion: str,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Gera o diagrama de calibração do vencedor e dos dois ensembles."""
    names = {
        "random_forest": "Random Forest",
        "gradient_boosting": "LightGBM",
        "mlp": "Rede neural MLP",
        "logistic_regression": "Regressão Logística",
        "decision_tree": "Árvore CART",
    }
    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=150)
    ax.plot([0, 1], [0, 1], "k--", label="Calibração ideal")
    rows = []
    for key in dict.fromkeys((champion, "random_forest", "gradient_boosting")):
        probabilities = best_models[key].predict_proba(X_test)[:, 1]
        observed, predicted = calibration_curve(y_test, probabilities, n_bins=10)
        bins = np.searchsorted(np.linspace(0, 1, 11)[1:-1], probabilities)
        counts = np.bincount(bins)
        rows.append(pd.DataFrame({
            "modelo": names[key], "prevista": predicted, "observada": observed,
            "n": counts[counts > 0],
        }))
        ax.plot(predicted, observed, "o-", label=names[key])

    ax.set_xlabel("Probabilidade média prevista")
    ax.set_ylabel("Frequência observada")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(reports_dir / "05_reliability_diagram.png")
    plt.close(fig)
    pd.concat(rows).to_csv(reports_dir / "05_reliability_diagram.csv", index=False)
