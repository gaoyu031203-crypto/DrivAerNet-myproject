from __future__ import annotations

from typing import Dict, List
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def evaluate_regression(y_true, y_pred) -> Dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def summarize_scores(score_list: List[float], n_splits: int) -> Dict[str, float]:
    arr = np.array(score_list, dtype=float)
    ci = t.ppf(0.975, n_splits - 1) * np.std(arr, ddof=0) / np.sqrt(n_splits)
    return {
        "mean_r2": float(np.mean(arr)),
        "std_r2": float(np.std(arr, ddof=0)),
        "ci": float(ci),
    }


def save_json(data: Dict, file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def save_prediction_csv(dataset_name: str, model_name: str, y_true, y_pred, file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "dataset_name": dataset_name,
        "model_name": model_name,
        "y_true": y_true,
        "y_pred": y_pred,
        "residual": y_true - y_pred,
    })
    df.to_csv(file_path, index=False, encoding="utf-8-sig")
