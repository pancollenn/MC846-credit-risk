"""Carregamento, sanidade e pré-processamento dos dados de crédito.

Módulo de dados que expõe interfaces para carregamento, sanitização e particionamento,
integrando-se ao script de sanitização `src/sanitization.py`.
"""

from __future__ import annotations

import pandas as pd
from src.sanitization import (
    DATA_PATH,
    DELINQUENCY_COLS,
    OUTLIER_COLS,
    RANDOM_STATE,
    TARGET_COL,
    inspect_dataset_sanity,
    load_raw_data,
    sanitize,
    split_stratified,
)


def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    """Lê o CSV bruto e descarta a coluna de índice do Kaggle."""
    return load_raw_data(path)


def sanity_report(df: pd.DataFrame) -> dict:
    """Retorna um dicionário com estatísticas de sanidade do dataset."""
    return inspect_dataset_sanity(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica regras de sanitização (sentinelas 96/98 -> NaN, age=0 -> NaN, capping p99.9)."""
    return sanitize(df, cap_outliers=True, percentile_cap=0.999)


def split(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide em treino (70%), validação (15%) e teste (15%) estratificados."""
    return split_stratified(
        df, val_size=val_size, test_size=test_size, random_state=random_state
    )


def load_and_prepare(
    path: str = DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pipeline de conveniência: load -> clean -> split."""
    df_raw = load_raw(path)
    df_clean = clean(df_raw)
    return split(df_clean)

