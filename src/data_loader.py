from __future__ import annotations

from typing import Dict, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    DATA_PATH,
    TARGET_COL,
    EXPERIMENT_COL,
    DESIGN_CATEGORY_COL,
    DROP_COLS,
    TEST_SIZE,
    RANDOM_STATE,
)


def load_raw_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def add_design_category(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[DESIGN_CATEGORY_COL] = df[EXPERIMENT_COL].astype(str).apply(lambda x: x.split("_")[0])
    return df


def basic_check(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("Data shape:", df.shape)
    print("Columns:")
    print(df.columns.tolist())
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print("=" * 60)


def get_datasets(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {
        "Fastback_F": df[df[DESIGN_CATEGORY_COL] == "F"].copy(),
        "Combined_All": df.copy(),
    }


def build_xy(dataset: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    missing_drop_cols = [c for c in DROP_COLS if c not in dataset.columns]
    if missing_drop_cols:
        raise ValueError(f"以下列不存在，无法 drop: {missing_drop_cols}")

    X = dataset.drop(columns=DROP_COLS)
    y = dataset[TARGET_COL]
    X = X.select_dtypes(include=["number"]).copy()
    return X, y


def split_train_test(X: pd.DataFrame, y: pd.Series):
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
