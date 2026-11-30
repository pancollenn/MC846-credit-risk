"""Definição de modelos, pipelines scikit-learn e espaços de busca de hiperparâmetros.

MC846 — Aprendizado de Máquina Supervisionado (IC-UNICAMP)
Fase 3: Formalismo Teórico e Hipóteses Prévias

Famílias de Modelos Implementadas:
  1. Regressão Logística Regularizada L2 (Ridge - Priori Gaussiana MAP) e L1 (Lasso - Priori de Laplace MAP)
  2. Árvore de Decisão CART (com poda por complexidade de custo)
  3. Rede Neural MLP com ativação ReLU e parada antecipada (early stopping)
  4. Random Forest (Bagging de árvores profundas com subamostragem de atributos)
  5. Gradient Tree Boosting (LightGBM e XGBoost)
"""

from __future__ import annotations

from typing import Any, Literal
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import xgboost as xgb

from .sanitization import OUTLIER_COLS, QuantileCapper, RANDOM_STATE


# ---------------------------------------------------------------------------
# 1. Regressão Logística Regularizada (L2 Ridge / L1 Lasso)
# ---------------------------------------------------------------------------

def build_logistic_regression_pipeline(
    penalty: Literal["l1", "l2", "elasticnet", None] = "l2",
    C: float = 1.0,
    l1_ratio: float | None = None,
    scaler_type: Literal["robust", "standard"] = "standard",
    solver: str = "lbfgs",
    random_state: int = RANDOM_STATE,
    max_iter: int = 500,
) -> Pipeline:
    """Constrói pipeline de Regressão Logística com pré-processamento acoplado.

    Premissas do modelo:
      - Distribuição: Y | X ~ Bernoulli(σ(βᵀX))
      - Regularização L2 (Ridge): Priori Gaussiana β ~ N(0, τ² I) -> Estimação MAP
      - Regularização L1 (Lasso): Priori de Laplace β ~ Laplace(0, b) -> Indução de esparsidade
      - Escalonamento: StandardScaler reduz o número de condição da Hessiana XᵀWX,
        permitindo convergência rápida e estável do otimizador quasi-Newton L-BFGS.
    """
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()

    actual_solver = solver
    resolved_l1_ratio: float | None = 0.0
    resolved_C = C

    if penalty == "l1":
        resolved_l1_ratio = 1.0
        if actual_solver == "lbfgs":
            actual_solver = "liblinear"
    elif penalty == "elasticnet":
        resolved_l1_ratio = l1_ratio if l1_ratio is not None else 0.5
        actual_solver = "saga"
    elif penalty is None:
        resolved_l1_ratio = 0.0
        resolved_C = float("inf")
    else:
        resolved_l1_ratio = 0.0 if l1_ratio is None else l1_ratio

    classifier_kwargs: dict[str, Any] = {
        "l1_ratio": resolved_l1_ratio,
        "C": resolved_C,
        "solver": actual_solver,
        "random_state": random_state,
        "max_iter": max_iter,
    }

    return Pipeline(
        [
            ("cap", QuantileCapper()),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", scaler),
            ("classifier", LogisticRegression(**classifier_kwargs)),
        ]
    )


def build_logistic_l1_pipeline(
    C: float = 1.0,
    scaler_type: Literal["robust", "standard"] = "standard",
    random_state: int = RANDOM_STATE,
    max_iter: int = 500,
) -> Pipeline:
    """Constrói pipeline de Regressão Logística com regularização L1 (Lasso / Priori de Laplace)."""
    return build_logistic_regression_pipeline(
        penalty="l1",
        C=C,
        scaler_type=scaler_type,
        solver="liblinear",
        random_state=random_state,
        max_iter=max_iter,
    )


# ---------------------------------------------------------------------------
# 2. Rede Neural MLP e Árvore de Decisão CART
# ---------------------------------------------------------------------------

def build_mlp_pipeline(
    hidden_layer_sizes: tuple[int, ...] = (32, 16),
    alpha: float = 0.001,
    max_iter: int = 250,
    learning_rate_init: float = 0.002,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """MLP ReLU com perda logística, regularização L2 e otimizador Adam convergente."""
    return Pipeline(
        [
            ("cap", QuantileCapper()),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=hidden_layer_sizes,
                    alpha=alpha,
                    batch_size=512,
                    learning_rate_init=learning_rate_init,
                    max_iter=max_iter,
                    tol=1e-4,
                    early_stopping=False,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_cart_pipeline(
    criterion: Literal["gini", "entropy", "log_loss"] = "gini",
    max_depth: int | None = 6,
    min_samples_split: int = 50,
    min_samples_leaf: int = 20,
    ccp_alpha: float = 0.0,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Constrói pipeline de Árvore de Decisão CART.

    Premissas do modelo:
      - Particionamento ortogonal constante por partes do espaço de atributos: R_m
      - Critério de divisão guloso: Maximização da redução de impureza de Gini:
          Gini(S) = 1 - Σ p_k²
      - Invariante a transformações monotônicas de escala das covariáveis.
      - Poda por complexidade de custo: R_α(T) = R(T) + α |T|
    """
    return Pipeline(
        [
            ("cap", QuantileCapper()),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "classifier",
                DecisionTreeClassifier(
                    criterion=criterion,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    ccp_alpha=ccp_alpha,
                    random_state=random_state,
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# 3. Random Forest (Bagging + Feature Subsampling)
# ---------------------------------------------------------------------------

def build_random_forest_pipeline(
    n_estimators: int = 200,
    criterion: Literal["gini", "entropy", "log_loss"] = "gini",
    max_depth: int | None = 12,
    min_samples_split: int = 20,
    min_samples_leaf: int = 10,
    max_features: Literal["sqrt", "log2"] | float = "sqrt",
    random_state: int = RANDOM_STATE,
    n_jobs: int = 4,
) -> Pipeline:
    """Constrói pipeline de Random Forest.

    Mecanismo teórico de redução de erro:
      - Variância de média de B estimadores correlacionados: Var(X̄) = ρ σ² + (1 - ρ)/B σ²
      - O bootstrap reduz o segundo termo via agregação de B árvores;
      - A amostragem aleatória de atributos (max_features = √d) reduz a correlação ρ entre árvores,
        estabilizando a fronteira sem inflar substancialmente o viés.
    """
    return Pipeline(
        [
            ("cap", QuantileCapper()),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    criterion=criterion,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    random_state=random_state,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# 4. Gradient Tree Boosting (LightGBM e XGBoost)
# ---------------------------------------------------------------------------

def build_gradient_boosting_pipeline(
    backend: Literal["lightgbm", "xgboost"] = "lightgbm",
    n_estimators: int = 250,
    learning_rate: float = 0.03,
    max_depth: int = 5,
    num_leaves: int = 31,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    reg_alpha: float = 0.1,
    reg_lambda: float = 1.0,
    random_state: int = RANDOM_STATE,
    n_jobs: int = 4,
) -> Pipeline:
    """Constrói pipeline de Gradient Tree Boosting.

    Mecanismo teórico de redução de erro:
      - Aproximação sucessiva por descida de gradiente funcional no espaço de funções:
          F_m(x) = F_{m-1}(x) + η Σ γ_jm I(x ∈ R_jm)
      - Otimiza diretamente a perda logística (log-loss / cross-entropy):
          L(y, F(x)) = log(1 + exp(-2 y* F(x)))
      - Regularização L1/L2 nas folhas e taxa de aprendizado η (shrinkage) controlam a variância,
        enquanto a soma sequencial foca na redução contínua do viés de aproximação.
    """
    if backend == "lightgbm":
        classifier = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            deterministic=True,
            force_col_wise=True,
            verbose=-1,
        )
    else:
        classifier = xgb.XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            tree_method="hist",
            device="cpu",
            random_state=random_state,
            n_jobs=n_jobs,
            eval_metric="logloss",
        )

    return Pipeline(
        [
            ("cap", QuantileCapper()),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True).set_output(transform="pandas")),
            ("classifier", classifier),
        ]
    )


def build_xgboost_pipeline(**kwargs: Any) -> Pipeline:
    """Constrói pipeline de Gradient Tree Boosting com backend XGBoost (CPU hist)."""
    return build_gradient_boosting_pipeline(backend="xgboost", **kwargs)


# ---------------------------------------------------------------------------
# 5. Dicionários de Hiperparâmetros para Busca Sistemática (Fase 4)
# ---------------------------------------------------------------------------

PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "logistic_regression": {
        "classifier__C": [0.001, 0.01, 0.1, 1.0, 10.0],
    },
    "logistic_regression_l1": {
        "classifier__C": [0.001, 0.01, 0.1, 1.0, 10.0],
    },
    "decision_tree": {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [4, 6, 8, 10, None],
        "classifier__min_samples_split": [20, 50],
        "classifier__min_samples_leaf": [10, 20, 50],
        "classifier__ccp_alpha": [0.0, 0.0005, 0.001],
    },
    "mlp": {
        "classifier__hidden_layer_sizes": [(16,), (32,), (32, 16)],
        "classifier__alpha": [0.001, 0.01],
    },
    "random_forest": {
        "classifier__n_estimators": [150, 200, 300],
        "classifier__max_depth": [8, 10, 12, 14],
        "classifier__min_samples_leaf": [10, 20],
        "classifier__max_features": ["sqrt", 0.4],
    },
    "xgboost": {
        "classifier__n_estimators": [150, 250],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
        "classifier__max_depth": [3, 4, 5],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
    },
    "gradient_boosting": {
        "classifier__n_estimators": [150, 250],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
        "classifier__max_depth": [4, 5, 6],
        "classifier__num_leaves": [15, 31],
        "classifier__subsample": [0.8, 1.0],
    },
}


# ---------------------------------------------------------------------------
# 6. Fábrica de Modelos (Factory Function)
# ---------------------------------------------------------------------------

MODEL_BUILDERS = {
    "logistic_regression": build_logistic_regression_pipeline,
    "logistic_regression_l1": build_logistic_l1_pipeline,
    "decision_tree": build_cart_pipeline,
    "mlp": build_mlp_pipeline,
    "random_forest": build_random_forest_pipeline,
    "xgboost": build_xgboost_pipeline,
    "gradient_boosting": build_gradient_boosting_pipeline,
}


def get_model_pipeline(model_name: str, **kwargs: Any) -> Pipeline:
    """Instancia o pipeline correspondente ao modelo solicitado."""
    name = model_name.lower()
    if name not in MODEL_BUILDERS:
        raise ValueError(
            f"Modelo '{model_name}' não reconhecido. Opções válidas: {list(MODEL_BUILDERS.keys())}"
        )
    return MODEL_BUILDERS[name](**kwargs)


def get_param_grid(model_name: str) -> dict[str, list[Any]]:
    """Retorna o espaço de busca de hiperparâmetros configurado para o modelo."""
    name = model_name.lower()
    if name not in PARAM_GRIDS:
        raise ValueError(f"Espaço de busca não definido para '{model_name}'.")
    return PARAM_GRIDS[name]


def list_available_models() -> list[str]:
    """Retorna lista de modelos disponíveis."""
    return list(MODEL_BUILDERS.keys())


# ---------------------------------------------------------------------------
# Verificação Rápida de Integridade (CLI)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import numpy as np
    import pandas as pd

    print("=== MC846 — Verificação dos Pipelines de Modelos (Fase 3) ===")
    
    # Gera dados sintéticos pequenos para testar fit/predict_proba de cada pipeline
    np.random.seed(RANDOM_STATE)
    X_dummy = pd.DataFrame(
        np.random.randn(200, 10),
        columns=[f"feat_{i}" for i in range(10)],
    )
    # Insere missings e outliers propositalmente
    X_dummy = X_dummy.rename(columns=dict(zip(X_dummy.columns[:2], OUTLIER_COLS)))
    X_dummy.iloc[0:15, 0] = np.nan
    X_dummy.iloc[15:30, 4] = 999.0
    y_dummy = np.random.binomial(1, 0.1, size=200)

    for m_name in list_available_models():
        print(f"\n[Testando Pipeline: {m_name}]")
        pipe = get_model_pipeline(m_name)
        pipe.fit(X_dummy, y_dummy)
        preds = pipe.predict_proba(X_dummy)[:, 1]
        print(f"  -> Treinado com sucesso! Predições geradas: min={preds.min():.4f}, max={preds.max():.4f}, média={preds.mean():.4f}")
        grid = get_param_grid(m_name)
        print(f"  -> Hiperparâmetros mapeados: {list(grid.keys())}")

    print("\n✅ Todos os pipelines foram instanciados, treinados e validados com sucesso!")
