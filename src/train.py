"""End-to-end training pipeline. Run with: python src/train.py"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Running `python src/train.py` puts src/ (not the project root) on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from config import (
    BEST_MODEL_NAME_PATH,
    BEST_MODEL_PATH,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_PATH,
    LOGISTIC_REGRESSION_PATH,
    PREPROCESSOR_PATH,
    PRIMARY_METRIC,
    PROCESSED_DATA_DIR,
    RANDOM_FOREST_PATH,
    RANDOM_STATE,
    THRESHOLD_PATH,
    THRESHOLD_SELECTION_METRIC,
    XGBOOST_PATH,
    ensure_project_directories,
)
from src import evaluate as ev
from src.data_loader import load_clean_data
from src.preprocessing import (
    fit_preprocessor,
    separate_features_target,
    split_data,
    transform_features,
)
from src.utils import (
    compute_classification_metrics,
    save_artifact,
    save_confusion_matrix_csv,
    save_final_metrics,
    save_model_comparison,
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = None
    from sklearn.ensemble import HistGradientBoostingClassifier
    XGBOOST_AVAILABLE = False

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBLEARN_AVAILABLE = True
except Exception:
    SMOTE = None
    ImbPipeline = None
    IMBLEARN_AVAILABLE = False


BOOSTER_NAME = "XGBoost" if XGBOOST_AVAILABLE else "HistGradientBoosting"


def make_logistic_regression() -> Any:
    """Baseline interpretable model with balanced class weights."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def make_random_forest() -> Any:
    """Bagged trees; balanced_subsample reweights each bootstrap sample."""
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def make_booster(y_train: pd.Series) -> Tuple[Any, Dict[str, Any]]:
    """Gradient boosting; XGBoost preferred, sklearn fallback documented.

    ``scale_pos_weight`` is computed from the TRAINING labels only:
    n_legitimate / n_fraud.
    """
    n_negative = int((y_train == 0).sum())
    n_positive = int((y_train == 1).sum())
    scale_pos_weight = n_negative / n_positive if n_positive else 1.0

    if XGBOOST_AVAILABLE:
        params = dict(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        )
        return XGBClassifier(**params), params

    params = dict(
        max_iter=300,
        max_depth=6,
        learning_rate=0.1,
        class_weight="balanced",  # sklearn>=1.2 analogue of scale_pos_weight
        random_state=RANDOM_STATE,
    )
    return HistGradientBoostingClassifier(**params), params


def fresh_estimator(model_name: str, y_train: pd.Series) -> Any:
    """Return a NEW unfitted estimator for a model name."""
    if model_name == "Logistic Regression":
        return make_logistic_regression()
    if model_name == "Random Forest":
        return make_random_forest()
    booster, _ = make_booster(y_train)
    return booster


def train_variant(
    model_name: str,
    estimator: Any,
    X_train_t: pd.DataFrame,
    y_train: pd.Series,
    use_smote: bool,
) -> Tuple[Any, float, Optional[Any]]:
    """Fit one (model, strategy) pair on the transformed training data."""
    start = time.perf_counter()
    pipeline = None
    if use_smote and IMBLEARN_AVAILABLE:
        pipeline = ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", estimator),
        ])
        pipeline.fit(X_train_t, y_train)
        fitted = pipeline.named_steps["model"]
    else:
        estimator.fit(X_train_t, y_train)
        fitted = estimator
    elapsed = time.perf_counter() - start
    return fitted, elapsed, pipeline


def predict_proba_any(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Fraud probabilities for bare sklearn/xgboost estimators."""
    return np.asarray(model.predict_proba(X))[:, 1]


def run_training() -> Dict[str, Any]:
    """Execute the full pipeline and return a summary dict."""
    ensure_project_directories()

    print("=" * 60)
    print("CREDIT CARD FRAUD DETECTION")
    print("=" * 60)

    from config import DATA_PATH
    df = load_clean_data(DATA_PATH)
    X, y = separate_features_target(df)

    n_total = len(df)
    n_fraud = int((y == 1).sum())
    print("\nDataset:")
    print(f"  Transactions: {n_total:,}")
    print(f"  Fraud Transactions: {n_fraud:,}")
    print(f"  Fraud Rate: {n_fraud / n_total:.4%}")

    splits = split_data(X, y)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["validation"]
    X_test, y_test = splits["test"]
    print("\nSplits (stratified, leakage-safe):")
    print(f"  Train: {len(X_train):,} rows / {int(y_train.sum()):,} fraud")
    print(f"  Validation: {len(X_val):,} rows / {int(y_val.sum()):,} fraud")
    print(f"  Test: {len(X_test):,} rows / {int(y_test.sum()):,} fraud "
          f"(held out)")

    preprocessor = fit_preprocessor(X_train)
    X_train_t = transform_features(preprocessor, X_train)
    X_val_t = transform_features(preprocessor, X_val)
    save_artifact(preprocessor, PREPROCESSOR_PATH)
    save_artifact(list(FEATURE_COLUMNS), FEATURE_COLUMNS_PATH)

    X_train_t.assign(Class=y_train.values).to_csv(
        PROCESSED_DATA_DIR / "train_transformed.csv", index=False)
    X_val_t.assign(Class=y_val.values).to_csv(
        PROCESSED_DATA_DIR / "validation_transformed.csv", index=False)

    _, booster_params = make_booster(y_train)
    candidate_names: List[str] = [
        "Logistic Regression", "Random Forest", BOOSTER_NAME,
    ]

    strategies = (["class_weight", "smote"] if IMBLEARN_AVAILABLE
                  else ["class_weight"])
    print(f"\nTraining 3 models x {len(strategies)} imbalance strategies "
          f"(SMOTE available: {IMBLEARN_AVAILABLE})...")
    print(f"Booster: {BOOSTER_NAME} params: {booster_params}")

    comparison_rows: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}
    val_proba: Dict[str, np.ndarray] = {}

    for model_name in candidate_names:
        best_for_model: Dict[str, Any] = {}
        for strategy in strategies:
            estimator = fresh_estimator(model_name, y_train)
            variant_model, seconds, _pipeline = train_variant(
                model_name, estimator, X_train_t, y_train,
                use_smote=(strategy == "smote"),
            )
            proba = predict_proba_any(variant_model, X_val_t)
            metrics = compute_classification_metrics(y_val, proba)
            best_for_model[strategy] = (variant_model, seconds, proba, metrics)
            print(f"  [{model_name} / {strategy}] val PR-AUC="
                  f"{metrics['pr_auc']:.4f} recall={metrics['recall']:.4f} "
                  f"({seconds:.1f}s)")

        winning_strategy = max(
            best_for_model,
            key=lambda s: best_for_model[s][3]["pr_auc"],
        )
        variant = best_for_model[winning_strategy]
        variant_model, seconds, proba, metrics = variant
        fitted_models[model_name] = variant_model
        val_proba[model_name] = proba

        comparison_rows.append({
            "model": model_name,
            "imbalance_strategy": winning_strategy,
            "evaluation_split": "validation",
            "accuracy": round(metrics["accuracy"], 6),
            "precision": round(metrics["precision"], 6),
            "recall": round(metrics["recall"], 6),
            "f1": round(metrics["f1"], 6),
            "roc_auc": round(metrics["roc_auc"], 6),
            "pr_auc": round(metrics["pr_auc"], 6),
            "training_time_seconds": round(seconds, 3),
        })

        artifact_path = {
            "Logistic Regression": LOGISTIC_REGRESSION_PATH,
            "Random Forest": RANDOM_FOREST_PATH,
            BOOSTER_NAME: XGBOOST_PATH,
        }[model_name]
        save_artifact(variant_model, artifact_path)

    comparison = save_model_comparison(comparison_rows)

    print("\nMODEL COMPARISON (validation set)")
    for row in comparison_rows:
        print(f"\n{row['model']}  (imbalance: {row['imbalance_strategy']})")
        print(f"  Accuracy:  {row['accuracy']:.4f}")
        print(f"  Precision: {row['precision']:.4f}")
        print(f"  Recall:    {row['recall']:.4f}")
        print(f"  F1:        {row['f1']:.4f}")
        print(f"  ROC-AUC:   {row['roc_auc']:.4f}")
        print(f"  PR-AUC:    {row['pr_auc']:.4f}")

    ev.save_curve_data(y_val, val_proba)
    ev.plot_combined_roc(y_val, val_proba, "roc_curves_combined.png")
    ev.plot_combined_pr(y_val, val_proba, "pr_curves_combined.png")
    ev.plot_model_comparison_bars(comparison)

    for name, prob in val_proba.items():
        y_pred = (prob >= 0.5).astype(int)
        ev.plot_confusion_matrix(
            y_val, y_pred, name, 0.5,
            f"confusion_matrix_{name.lower().replace(' ', '_')}.png",
        )

    best_row = comparison.loc[comparison[PRIMARY_METRIC].idxmax()]
    best_name = str(best_row["model"])
    best_model = fitted_models[best_name]
    save_artifact(best_model, BEST_MODEL_PATH)
    save_artifact(best_name, BEST_MODEL_NAME_PATH)

    best_val_proba = val_proba[best_name]
    analysis = ev.threshold_analysis(y_val, best_val_proba)
    optimized_threshold = ev.select_threshold(
        analysis, metric=THRESHOLD_SELECTION_METRIC)
    save_artifact(float(optimized_threshold), THRESHOLD_PATH)

    print("\n" + "=" * 60)
    print("BEST MODEL")
    print("=" * 60)
    print(f"Name: {best_name}")
    print(f"Accuracy: {best_row['accuracy']:.4f}")
    print(f"Precision: {best_row['precision']:.4f}")
    print(f"Recall: {best_row['recall']:.4f}")
    print(f"F1: {best_row['f1']:.4f}")
    print(f"ROC-AUC: {best_row['roc_auc']:.4f}")
    print(f"PR-AUC: {best_row['pr_auc']:.4f}")
    print(f"Optimized Threshold: {optimized_threshold:.2f} "
          f"(selected on validation by {THRESHOLD_SELECTION_METRIC})")

    X_test_t = transform_features(preprocessor, X_test)
    test_proba = predict_proba_any(best_model, X_test_t)
    final_metrics = compute_classification_metrics(
        y_test, test_proba, optimized_threshold)
    save_final_metrics(final_metrics, best_name)
    save_confusion_matrix_csv(final_metrics)
    ev.plot_confusion_matrix(
        y_test, (test_proba >= optimized_threshold).astype(int),
        f"{best_name} (final test)", optimized_threshold,
        "confusion_matrix_final_test.png",
    )

    print("\nFINAL EVALUATION (untouched test set, single pass)")
    print(f"  Model: {best_name} | Threshold: {optimized_threshold:.2f}")
    print(f"  Accuracy:  {final_metrics['accuracy']:.4f}")
    print(f"  Precision: {final_metrics['precision']:.4f}")
    print(f"  Recall:    {final_metrics['recall']:.4f}")
    print(f"  F1:        {final_metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {final_metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:    {final_metrics['pr_auc']:.4f}")
    print(f"  Confusion matrix: TP={final_metrics['tp']} "
          f"FP={final_metrics['fp']} FN={final_metrics['fn']} "
          f"TN={final_metrics['tn']}")

    print("\nArtifacts written to models/ and reports/.")
    return {
        "best_model": best_name,
        "threshold": optimized_threshold,
        "comparison": comparison,
        "final_metrics": final_metrics,
        "xgboost_available": XGBOOST_AVAILABLE,
    }


def main() -> None:
    """CLI entry point."""
    run_training()


if __name__ == "__main__":
    main()