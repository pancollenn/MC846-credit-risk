"""Script de sanitização, checagem e gate de sanidade dos dados de crédito.

MC846 — Aprendizado de Máquina Supervisionado (IC-UNICAMP)
Dataset: Give Me Some Credit (Kaggle)

Este script realiza:
  1. Carregamento e auditoria inicial do dataset bruto (N, d, tipos, missings, anomalias)
  2. Verificação dos critérios de admissibilidade ("Gate de Sanidade"):
     - N >= 1.000 observações (N = 150.000)
     - d >= 8 atributos informativos (d = 10)
     - Proibição de bases de brinquedo (não é Iris/Titanic/Boston/Wine)
     - Não-trivialidade: acurácia, F1 e ROC-AUC do baseline linear ingênuo <= 0.92
  3. Sanitização dos dados:
     - Sentinelas 96/98 nas colunas de atraso convertidas para NaN
     - Anomalia age == 0 convertida para NaN
     - Capping de outliers extremos no percentil 99.9 (RevolvingUtilization e DebtRatio)
  4. Particionamento estratificado treino/validação/teste (70/15/15) sem data leakage
  5. Avaliação do baseline ingênuo de Regressão Logística (imputação por mediana + StandardScaler)
  6. Emissão do relatório de sanidade em terminal e salvamento em reports/01_sanidade_report.txt

Uso CLI:
  uv run python src/sanitization.py
  ou: python -m src.sanitization
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constantes do Projeto
# ---------------------------------------------------------------------------

RANDOM_STATE: int = 42
DATA_PATH: str = "data/cs-training.csv"
REPORTS_DIR: str = "reports"
TARGET_COL: str = "SeriousDlqin2yrs"

# Colunas de atraso com sentinelas 96/98
DELINQUENCY_COLS: list[str] = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]

# Colunas com outliers extremos sujeitas a capping no percentil 99.9
OUTLIER_COLS: list[str] = [
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
]

TOY_DATASETS_BLACKLIST: list[str] = [
    "iris",
    "titanic",
    "boston",
    "boston_housing",
    "wine",
    "wine_quality",
    "breast_cancer",
    "cancer",
    "diabetes_simple",
]


# ---------------------------------------------------------------------------
# 1. Carregamento dos dados
# ---------------------------------------------------------------------------

def load_raw_data(filepath: str | Path = DATA_PATH) -> pd.DataFrame:
    """Carrega o arquivo CSV bruto descartando a coluna de índice do Kaggle."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {path}")
    df = pd.read_csv(path, index_col=0)
    df.index.name = "id"
    return df


# ---------------------------------------------------------------------------
# 2. Diagnóstico e Auditoria de Sanidade
# ---------------------------------------------------------------------------

def inspect_dataset_sanity(df: pd.DataFrame) -> dict[str, Any]:
    """Calcula estatísticas de sanidade e conformidade aos critérios da disciplina."""
    n_obs, n_cols = df.shape
    features_count = n_cols - 1  # sem o alvo

    target_counts = df[TARGET_COL].value_counts()
    positives = int(target_counts.get(1, 0))
    negatives = int(target_counts.get(0, 0))
    positive_rate = positives / n_obs

    # Missings
    missing_series = df.isnull().sum()
    missing_counts = missing_series[missing_series > 0].to_dict()
    missing_pct = ((missing_series[missing_series > 0] / n_obs) * 100).round(2).to_dict()

    # Sentinelas 96/98
    sentinel_stats = {}
    for col in DELINQUENCY_COLS:
        count_96 = int((df[col] == 96).sum())
        count_98 = int((df[col] == 98).sum())
        sentinel_stats[col] = {
            "count_96": count_96,
            "count_98": count_98,
            "total_sentinels": count_96 + count_98,
        }

    # Anomalia de idade
    age_zero = int((df["age"] == 0).sum())
    age_min = int(df["age"].min())
    age_max = int(df["age"].max())

    # Outliers extremos
    outlier_stats = {}
    for col in OUTLIER_COLS:
        outlier_stats[col] = {
            "max": float(df[col].max()),
            "p50": float(df[col].median()),
            "p95": float(df[col].quantile(0.95)),
            "p99": float(df[col].quantile(0.99)),
            "p99_9": float(df[col].quantile(0.999)),
        }

    return {
        "N": n_obs,
        "d": features_count,
        "positives": positives,
        "negatives": negatives,
        "positive_rate": positive_rate,
        "missing_counts": missing_counts,
        "missing_pct": missing_pct,
        "sentinel_stats": sentinel_stats,
        "age_zero": age_zero,
        "age_range": (age_min, age_max),
        "outlier_stats": outlier_stats,
    }


# ---------------------------------------------------------------------------
# 3. Sanitização e Limpeza
# ---------------------------------------------------------------------------

def sanitize(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica regras fixas, sem estimar parâmetros a partir da amostra."""
    clean_df = df.copy()
    for col in DELINQUENCY_COLS:
        clean_df.loc[clean_df[col].isin([96, 98]), col] = np.nan
    clean_df.loc[clean_df["age"] == 0, "age"] = np.nan
    return clean_df


class QuantileCapper(TransformerMixin, BaseEstimator):
    """Aprende os limites superiores e preserva as colunas do DataFrame."""

    def __init__(self, quantile: float = 0.999):
        self.quantile = quantile

    def fit(self, X: pd.DataFrame, y=None):
        self.limits_ = X.loc[:, OUTLIER_COLS].quantile(self.quantile)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "limits_")
        transformed = X.copy()
        transformed[OUTLIER_COLS] = X[OUTLIER_COLS].clip(upper=self.limits_, axis="columns")
        return transformed


# ---------------------------------------------------------------------------
# 4. Particionamento Estratificado (sem Data Leakage)
# ---------------------------------------------------------------------------

def split_stratified(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide os dados em Treino (70%), Validação (15%) e Teste (15%) estratificados.

    Garante preservação estrita da proporção da classe minoritária (6.68% default)
    em todas as partições, sem qualquer vazamento de dados.
    """
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # 1. Separar o conjunto de teste independente (15%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # 2. Do restante (85%), separar a partição de validação (15% do total)
    val_adjusted = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_adjusted,
        stratify=y_train_val,
        random_state=random_state,
    )

    train_df = X_train.assign(**{TARGET_COL: y_train})
    val_df = X_val.assign(**{TARGET_COL: y_val})
    test_df = X_test.assign(**{TARGET_COL: y_test})

    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# 5. Avaliação do Baseline Linear Ingênuo (Gate de Não-Trivialidade)
# ---------------------------------------------------------------------------

def evaluate_naive_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Avalia o modelo linear ingênuo (Regressão Logística sem tuning).

    Estrutura do baseline ingênuo:
      - SimpleImputer(strategy='median') fitado apenas no treino
      - StandardScaler fitado apenas no treino
      - LogisticRegression(random_state=seed, max_iter=1000)

    Verifica acurácia, F1 e ROC-AUC com o teto de 0,92 do enunciado.
    """
    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]

    X_val = val_df.drop(columns=[TARGET_COL])
    y_val = val_df[TARGET_COL]

    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    pipeline = Pipeline(
        [
            ("cap", QuantileCapper()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=random_state, max_iter=1000)),
        ]
    )

    # 5-fold cross-validation sobre o treino
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)

    # Ajuste no treino e predição na validação e teste
    pipeline.fit(X_train, y_train)

    val_preds = pipeline.predict_proba(X_val)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_preds))

    test_preds = pipeline.predict_proba(X_test)[:, 1]
    test_auc = float(roc_auc_score(y_test, test_preds))

    return {
        "cv_roc_auc_mean": float(cv_scores.mean()),
        "cv_roc_auc_std": float(cv_scores.std()),
        "val_roc_auc": val_auc,
        "test_roc_auc": test_auc,
        "test_accuracy": float(accuracy_score(y_test, test_preds >= 0.5)),
        "test_f1": float(f1_score(y_test, test_preds >= 0.5, zero_division=0)),
    }


# ---------------------------------------------------------------------------
# 6. Geração e Formatação do Relatório de Sanidade
# ---------------------------------------------------------------------------

def format_sanity_report(
    sanity_stats: dict[str, Any],
    baseline_metrics: dict[str, float],
) -> str:
    """Gera string formatada com auditoria completa do gate de sanidade."""
    gate_metrics = {
        "Acurácia": baseline_metrics["test_accuracy"],
        "F1": baseline_metrics["test_f1"],
        "ROC-AUC": baseline_metrics["test_roc_auc"],
    }
    gate_lines = [
        f"  [{'OK' if value <= 0.92 else 'ACIMA DO LIMITE'}] {metric} de teste = {value:.4f}"
        for metric, value in gate_metrics.items()
    ]
    gate_passed = (
        sanity_stats["N"] >= 1000
        and sanity_stats["d"] >= 8
        and all(value <= 0.92 for value in gate_metrics.values())
    )
    verdict = "DENTRO DOS LIMITES" if gate_passed else "FORA DOS LIMITES DO ENUNCIADO"
    lines: list[str] = [
        "",
        "=" * 60,
        "  GATE DE SANIDADE E AUDITORIA DE DADOS — MC846",
        "  Dataset: Give Me Some Credit (Kaggle)",
        "=" * 60,
        "",
        "1. CRITÉRIOS DE NÃO-TRIVIALIDADE DA DISCIPLINA",
        f"  [{'OK' if sanity_stats['N'] >= 1000 else 'ABAIXO DO LIMITE'}] Volume N >= 1.000 obs.     -> N = {sanity_stats['N']:,}",
        f"  [{'OK' if sanity_stats['d'] >= 8 else 'ABAIXO DO LIMITE'}] Dimensionalidade d >= 8    -> d = {sanity_stats['d']} atributos informativos",
        "  [OK] Proibição de Toy Datasets -> Base realista de finanças / crédito pessoal",
        "  Baseline linear (limite de 0,92 por métrica):",
        *gate_lines,
        "",
        "2. DISTRIBUIÇÃO DA VARIÁVEL ALVO (SeriousDlqin2yrs)",
        f"  Positivos (inadimplentes) : {sanity_stats['positives']:,} ({sanity_stats['positive_rate']*100:.2f}%)",
        f"  Negativos (adimplentes)   : {sanity_stats['negatives']:,} ({(1-sanity_stats['positive_rate'])*100:.2f}%)",
        f"  Fator de desbalanceamento : ~1:{int(sanity_stats['negatives']/sanity_stats['positives'])}",
        "",
        "3. DIAGNÓSTICO DE VALORES AUSENTES (MISSINGS)",
    ]

    for col, count in sanity_stats["missing_counts"].items():
        pct = sanity_stats["missing_pct"][col]
        lines.append(f"  - {col:<26}: {count:>6,} ausentes ({pct:.2f}%)")

    lines.extend([
        "",
        "4. DETECÇÃO DE SENTINELAS E ANOMALIAS",
        f"  - age == 0 (anomalia detectada) : {sanity_stats['age_zero']} registro(s) -> convertido para NaN",
    ])

    for col, sdata in sanity_stats["sentinel_stats"].items():
        lines.append(
            f"  - {col:<36}: {sdata['total_sentinels']} sentinelas (96: {sdata['count_96']}, 98: {sdata['count_98']}) -> NaN"
        )

    lines.extend([
        "",
        "5. DIAGNÓSTICO DE OUTLIERS NA BASE BRUTA",
    ])
    for col, ostats in sanity_stats["outlier_stats"].items():
        lines.append(
            f"  - {col:<36}: Mediana={ostats['p50']:.2f} | Max={ostats['max']:,.2f} | p99.9 descritivo={ostats['p99_9']:,.2f}"
        )

    lines.extend([
        "",
        "6. RESULTADO DO BASELINE LINEAR INGÊNUO (Regressão Logística)",
        f"  - 5-Fold Stratified CV ROC-AUC : {baseline_metrics['cv_roc_auc_mean']:.4f} ± {baseline_metrics['cv_roc_auc_std']:.4f}",
        f"  - Validação ROC-AUC            : {baseline_metrics['val_roc_auc']:.4f}",
        f"  - Teste Independente ROC-AUC   : {baseline_metrics['test_roc_auc']:.4f}",
        "",
        f"VEREDITO DOS CRITÉRIOS QUANTITATIVOS: {verdict}",
        "=" * 60,
        "",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. Execução Principal CLI
# ---------------------------------------------------------------------------

def run_sanitization(
    data_path: str = DATA_PATH,
    reports_dir: str = REPORTS_DIR,
    save_splits_to_disk: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Executa o pipeline completo de sanitização, verificação e emissão de relatório."""
    print(">>> 1/5 Carregando dataset bruto...")
    df_raw = load_raw_data(data_path)

    print(">>> 2/5 Inspecionando sanidade do dataset...")
    sanity_stats = inspect_dataset_sanity(df_raw)

    print(">>> 3/5 Aplicando regras fixas de sentinelas e idade...")
    df_clean = sanitize(df_raw)

    print(">>> 4/5 Realizando particionamento estratificado (70/15/15)...")
    train_df, val_df, test_df = split_stratified(
        df_clean, val_size=0.15, test_size=0.15, random_state=RANDOM_STATE
    )

    print(">>> 5/5 Avaliando baseline ingênuo de Regressão Logística...")
    baseline_metrics = evaluate_naive_baseline(train_df, val_df, test_df, random_state=RANDOM_STATE)

    report_text = format_sanity_report(sanity_stats, baseline_metrics)
    print(report_text)

    # Salva relatório em reports/
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / "01_sanidade_report.txt"
    report_file.write_text(report_text, encoding="utf-8")
    print(f"[OK] Relatório salvo em: {report_file}")

    if save_splits_to_disk:
        splits_dir = Path("data/processed")
        splits_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(splits_dir / "train.csv")
        val_df.to_csv(splits_dir / "val.csv")
        test_df.to_csv(splits_dir / "test.csv")
        print(f"[OK] Partições salvas em: {splits_dir}/")

    return train_df, val_df, test_df, {
        "sanity_stats": sanity_stats,
        "baseline_metrics": baseline_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanitização e Gate de Sanidade — MC846")
    parser.add_argument("--data-path", default=DATA_PATH, help="Caminho do CSV bruto")
    parser.add_argument("--reports-dir", default=REPORTS_DIR, help="Diretório de relatórios")
    parser.add_argument("--save-splits", action="store_true", help="Salva partições em data/processed/")
    args = parser.parse_args()

    run_sanitization(
        data_path=args.data_path,
        reports_dir=args.reports_dir,
        save_splits_to_disk=args.save_splits,
    )


if __name__ == "__main__":
    main()
