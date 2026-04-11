from pathlib import Path

PROJECT_ROOT = Path(r"E:\DrivAerNet\myproject")
DATA_PATH = PROJECT_ROOT / "data" / "DrivAerNet_ParametricData.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
METRIC_DIR = OUTPUT_DIR / "metrics"
PRED_DIR = OUTPUT_DIR / "predictions"

TARGET_COL = "Average Cd"
STD_COL = "Std Cd"
EXPERIMENT_COL = "Experiment"
DESIGN_CATEGORY_COL = "Design_Category"

DROP_COLS = [EXPERIMENT_COL, TARGET_COL, STD_COL, DESIGN_CATEGORY_COL]

TEST_SIZE = 0.2
RANDOM_STATE = 42

DATASET_SIZES = [0.2, 0.4, 0.6, 0.8, 0.95]
N_SPLITS = 20

DATASET_NAMES = ["Fastback_F", "Combined_All"]

USE_AUTOGLUON = False
MODELS_TO_RUN = ["XGBoost", "LightGBM", "RandomForest", "GradientBoosting"]

XGB_PARAMS = {
    "objective": "reg:squarederror",
    "random_state": RANDOM_STATE,
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
}

LGB_PARAMS = {
    "objective": "regression",
    "random_state": RANDOM_STATE,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
}

RF_PARAMS = {
    "random_state": RANDOM_STATE,
    "n_estimators": 300,
    "max_depth": None,
    "n_jobs": -1,
}

GBR_PARAMS = {
    "random_state": RANDOM_STATE,
    "n_estimators": 300,
    "learning_rate": 0.05,
}
