"""Shared helpers: artifact persistence, metric computation, and plotting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import (
    COMPARISON_CSV,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_PATH,
    FINAL_CONFUSION_MATRIX_CSV,
    FINAL_METRICS_JSON,
    FIGURE_DIR,
    REPORT_DIR,
)


def save_artifact(obj: Any, path: Path) -> Path:
    """Persist ``obj`` to ``path`` with joblib and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load_artifact(path: Path) -> Any:
    """Load a joblib artifact, raising a clear error if it is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Required artifact not found: '{path}'. "
            f"Run 'python src/train.py' to generate model artifacts."
        )
    return joblib.load(path)


def artifact_exists(path: Path) -> bool:
    """Return True when an artifact file exists."""
    return Path(path).exists()


def compute_classification_metrics(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute the metric suite from true labels and fraud probabilities."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    y_pred = (y_prob >= threshold).astype(int)

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "threshold": float(threshold),
    }

    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        metrics["roc_auc"] = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics.update({
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    })
    return metrics


def metric_value(metrics: Dict[str, float], key: str) -> float:
    """Safely fetch a metric; NaN-safe for model comparison sorting."""
    value = metrics.get(key, float("nan"))
    if value is None or np.isnan(value):
        return float("-inf")
    return float(value)


def save_model_comparison(rows: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """Persist the model comparison table to reports/model_comparison.csv."""
    comparison = pd.DataFrame(rows)
    column_order = [
        "model", "imbalance_strategy", "accuracy", "precision", "recall",
        "f1", "roc_auc", "pr_auc", "training_time_seconds",
    ]
    ordered = [c for c in column_order if c in comparison.columns]
    extra = [c for c in comparison.columns if c not in ordered]
    comparison = comparison[ordered + extra]
    COMPARISON_CSV.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_CSV, index=False)
    return comparison


def save_final_metrics(metrics: Dict[str, Any], model_name: str) -> None:
    """Write final hold-out test metrics to reports/final_metrics.json."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"model": model_name, **metrics}
    FINAL_METRICS_JSON.write_text(json.dumps(payload, indent=2))


def save_confusion_matrix_csv(metrics: Dict[str, float]) -> None:
    """Save the final confusion matrix counts as a small labelled CSV."""
    cm = pd.DataFrame(
        [[metrics.get("tn", 0), metrics.get("fp", 0)],
         [metrics.get("fn", 0), metrics.get("tp", 0)]],
        index=["Actual Legitimate", "Actual Fraud"],
        columns=["Predicted Legitimate", "Predicted Fraud"],
    )
    cm.to_csv(FINAL_CONFUSION_MATRIX_CSV)


def load_model_comparison() -> Optional[pd.DataFrame]:
    """Load the saved model comparison table, or None when unavailable."""
    if COMPARISON_CSV.exists():
        return pd.read_csv(COMPARISON_CSV)
    return None


def load_final_metrics() -> Optional[Dict[str, Any]]:
    """Load the final test metrics JSON, or None when unavailable."""
    if FINAL_METRICS_JSON.exists():
        return json.loads(FINAL_METRICS_JSON.read_text())
    return None


def load_feature_columns() -> list:
    """Return the saved feature column order, falling back to config."""
    if FEATURE_COLUMNS_PATH.exists():
        return list(load_artifact(FEATURE_COLUMNS_PATH))
    return list(FEATURE_COLUMNS)


def save_figure(fig, filename: str) -> Path:
    """Save a matplotlib figure under reports/figures."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path
