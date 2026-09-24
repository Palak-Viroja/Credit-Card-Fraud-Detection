"""Central configuration for the Credit Card Fraud Detection project.

All paths, constants, and tunable settings live here so that no hard-coded
values are scattered across the codebase. Every module imports configuration
from this file.
"""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

# Kaggle creditcard.csv; downloaded by the user, never redistributed.
DATA_PATH: Path = RAW_DATA_DIR / "creditcard.csv"

MODEL_DIR: Path = PROJECT_ROOT / "models"
REPORT_DIR: Path = PROJECT_ROOT / "reports"
FIGURE_DIR: Path = REPORT_DIR / "figures"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20          # share of the full dataset held out for test
VALIDATION_SIZE: float = 0.20    # share of the full dataset for validation

DEFAULT_THRESHOLD: float = 0.50
# Fraud is extremely rare, so PR-AUC (average precision) drives model
# selection; accuracy is reported but never used for selection on its own.
PRIMARY_METRIC: str = "pr_auc"
# Maximise validation F1, which balances missed fraud against the cost of
# false alarms and manual review.
THRESHOLD_SELECTION_METRIC: str = "f1"

THRESHOLD_GRID: list = [
    0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
]

# Bounds for the interactive threshold slider in the Streamlit app.
THRESHOLD_MIN: float = 0.01
THRESHOLD_MAX: float = 0.99

TARGET_COLUMN: str = "Class"
TIME_COLUMN: str = "Time"
AMOUNT_COLUMN: str = "Amount"
PCA_COLUMNS: list = [f"V{i}" for i in range(1, 29)]

# Canonical feature order, identical for training and inference.
FEATURE_COLUMNS: list = [TIME_COLUMN] + PCA_COLUMNS + [AMOUNT_COLUMN]
REQUIRED_COLUMNS: list = FEATURE_COLUMNS + [TARGET_COLUMN]

MODEL_FILENAMES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost.pkl",
    # Fallback name used only when the xgboost package is unavailable.
    "HistGradientBoosting": "xgboost.pkl",
}

LOGISTIC_REGRESSION_PATH: Path = MODEL_DIR / "logistic_regression.pkl"
RANDOM_FOREST_PATH: Path = MODEL_DIR / "random_forest.pkl"
XGBOOST_PATH: Path = MODEL_DIR / "xgboost.pkl"
BEST_MODEL_PATH: Path = MODEL_DIR / "best_model.pkl"
BEST_MODEL_NAME_PATH: Path = MODEL_DIR / "best_model_name.pkl"
PREPROCESSOR_PATH: Path = MODEL_DIR / "preprocessor.pkl"
FEATURE_COLUMNS_PATH: Path = MODEL_DIR / "feature_columns.pkl"
THRESHOLD_PATH: Path = MODEL_DIR / "threshold.pkl"

COMPARISON_CSV: Path = REPORT_DIR / "model_comparison.csv"
THRESHOLD_ANALYSIS_CSV: Path = REPORT_DIR / "threshold_analysis.csv"
IMBALANCE_COMPARISON_CSV: Path = (
    REPORT_DIR / "imbalance_strategy_comparison.csv"
)
FINAL_METRICS_JSON: Path = REPORT_DIR / "final_metrics.json"
FINAL_CONFUSION_MATRIX_CSV: Path = REPORT_DIR / "final_confusion_matrix.csv"
ROC_CURVES_CSV: Path = REPORT_DIR / "roc_curves.csv"
PR_CURVES_CSV: Path = REPORT_DIR / "pr_curves.csv"


def ensure_project_directories() -> None:
    """Create every directory the project writes to, if missing."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODEL_DIR,
        REPORT_DIR,
        FIGURE_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)