from __future__ import annotations

from typing import Callable, Dict
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ModuleNotFoundError:
    xgb = None
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ModuleNotFoundError:
    lgb = None
    LGB_AVAILABLE = False

from config import (
    XGB_PARAMS,
    LGB_PARAMS,
    RF_PARAMS,
    GBR_PARAMS,
    USE_AUTOGLUON,
    MODELS_TO_RUN,
)

if USE_AUTOGLUON:
    try:
        from autogluon.tabular import TabularDataset, TabularPredictor
        AUTOGLUON_AVAILABLE = True
    except ModuleNotFoundError:
        TabularDataset = None
        TabularPredictor = None
        AUTOGLUON_AVAILABLE = False
else:
    TabularDataset = None
    TabularPredictor = None
    AUTOGLUON_AVAILABLE = False


def get_model_builders() -> Dict[str, Callable]:
    model_builders = {
        "RandomForest": lambda: RandomForestRegressor(**RF_PARAMS),
        "GradientBoosting": lambda: GradientBoostingRegressor(**GBR_PARAMS),
    }

    if XGB_AVAILABLE:
        model_builders["XGBoost"] = lambda: xgb.XGBRegressor(**XGB_PARAMS)
    else:
        print("[WARN] xgboost is not installed; skipping XGBoost model.")

    if LGB_AVAILABLE:
        model_builders["LightGBM"] = lambda: lgb.LGBMRegressor(**LGB_PARAMS)
    else:
        print("[WARN] lightgbm is not installed; skipping LightGBM model.")

    if USE_AUTOGLUON and AUTOGLUON_AVAILABLE:
        model_builders["AutoGluon"] = lambda: TabularPredictor(
            label="Average_Cd",
            problem_type="regression",
            eval_metric="r2",
        )
    elif USE_AUTOGLUON and not AUTOGLUON_AVAILABLE:
        print("[WARN] AutoGluon is enabled but not installed; skipping AutoGluon model.")

    return {
        k: v for k, v in model_builders.items()
        if k in MODELS_TO_RUN or (USE_AUTOGLUON and k == "AutoGluon")
    }


def subsample_training_data(
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    train_size: float,
    split_seed: int,
):
    X_train, _, y_train, _ = train_test_split(
        X_train_full,
        y_train_full,
        train_size=train_size,
        random_state=split_seed,
    )
    return X_train, y_train


def fit_predict_standard_model(
    model_builder: Callable,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
):
    model = model_builder()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, y_pred


def fit_predict_autogluon(
    model_builder: Callable,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
):
    if not AUTOGLUON_AVAILABLE:
        raise ModuleNotFoundError("AutoGluon is not installed.")

    train_data = TabularDataset(pd.DataFrame(X_train).assign(Average_Cd=y_train))
    test_data = TabularDataset(pd.DataFrame(X_test).assign(Average_Cd=y_test))
    predictor = model_builder().fit(train_data)
    y_pred = predictor.predict(test_data)
    return predictor, y_pred
