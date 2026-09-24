"""Model evaluation: metrics, curves, confusion matrices, and plots."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless backend for server-side figure generation

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from config import (
    COMPARISON_CSV,
    PR_CURVES_CSV,
    REPORT_DIR,
    ROC_CURVES_CSV,
    THRESHOLD_ANALYSIS_CSV,
    THRESHOLD_GRID,
)
from src.utils import compute_classification_metrics, save_figure

_STYLE = ("seaborn-v0_8-whitegrid"
          if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.style.use(_STYLE)

ACCENT = "#E74C3C"   # fraud
NEUTRAL = "#2E86C1"  # legitimate

# numpy >= 2.0 renamed trapz -> trapezoid (trapz was removed).
_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def evaluate_model(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Full metric suite for one model (delegates to utils)."""
    return compute_classification_metrics(y_true, y_prob, threshold)


def compare_models(
    results: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Build and persist the model comparison table from training results."""
    return _save_comparison(results)


def _save_comparison(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    comparison = pd.DataFrame(rows)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_CSV, index=False)
    return comparison


def save_curve_data(
    y_true: Iterable[int],
    proba_by_model: Dict[str, np.ndarray],
) -> None:
    """Persist ROC and PR curve points for every model to CSV."""
    y_true = np.asarray(y_true).astype(int)
    roc_frames, pr_frames = [], []

    for name, prob in proba_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        precision, recall, _ = precision_recall_curve(y_true, prob)
        roc_frames.append(pd.DataFrame({
            "model": name, "fpr": fpr, "tpr": tpr,
        }))
        pr_frames.append(pd.DataFrame({
            "model": name,
            "recall": recall,
            "precision": precision,
        }))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    roc_table = pd.concat(roc_frames, ignore_index=True)
    roc_table.to_csv(ROC_CURVES_CSV, index=False)
    pr_table = pd.concat(pr_frames, ignore_index=True)
    pr_table.to_csv(PR_CURVES_CSV, index=False)


def plot_metric_bars(comparison: pd.DataFrame, metric: str, filename: str,
                     title: Optional[str] = None) -> None:
    """Bar chart of one metric across models (saved to reports/figures)."""
    data = comparison.sort_values(metric, ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(data["model"], data[metric],
                  color=[NEUTRAL, "#58D68D", "#AF7AC5"][: len(data)])
    ax.set_title(title or f"Model {metric.upper()} Comparison", fontsize=13,
                 fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric.replace("_", " ").upper())
    ax.set_ylim(0, 1.05)
    for bar, value in zip(bars, data[metric]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{value:.4f}", ha="center", va="bottom", fontsize=10)
    plt.xticks(rotation=15)
    fig.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)


def plot_model_comparison_bars(comparison: pd.DataFrame) -> None:
    """Persist per-metric comparison bar charts required by the spec."""
    plot_metric_bars(comparison, "accuracy", "model_accuracy_comparison.png")
    plot_metric_bars(comparison, "precision", "model_precision_comparison.png")
    plot_metric_bars(comparison, "recall", "model_recall_comparison.png")
    plot_metric_bars(comparison, "f1", "model_f1_comparison.png")
    plot_metric_bars(comparison, "roc_auc", "model_roc_auc_comparison.png")
    plot_metric_bars(comparison, "pr_auc", "model_pr_auc_comparison.png")


def plot_combined_roc(
    y_true: Iterable[int],
    proba_by_model: Dict[str, np.ndarray],
    filename: str = "roc_curves_combined.png",
) -> Dict[str, float]:
    """Plot ROC curves for all models; persist points; return AUCs."""
    y_true = np.asarray(y_true).astype(int)
    aucs: Dict[str, float] = {}
    fig, ax = plt.subplots(figsize=(7.5, 6))

    for name, prob in proba_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc = float(_TRAPZ(tpr, fpr))
        aucs[name] = auc
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)
    return aucs


def plot_combined_pr(
    y_true: Iterable[int],
    proba_by_model: Dict[str, np.ndarray],
    filename: str = "pr_curves_combined.png",
) -> Dict[str, float]:
    """Plot Precision-Recall curves for all models; return AP scores."""
    y_true = np.asarray(y_true).astype(int)
    aps: Dict[str, float] = {}
    prevalence = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(7.5, 6))

    for name, prob in proba_by_model.items():
        precision, recall, _ = precision_recall_curve(y_true, prob)
        ap = float(average_precision_score(y_true, prob))
        aps[name] = ap
        ax.plot(recall, precision, lw=2, label=f"{name} (AP={ap:.4f})")

    ax.axhline(prevalence, color="k", linestyle="--", lw=1,
               label=f"Baseline ({prevalence:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Model Comparison",
                 fontweight="bold")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)
    return aps


def plot_confusion_matrix(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    model_name: str,
    threshold: float = 0.5,
    filename: Optional[str] = None,
) -> np.ndarray:
    """Render and save a labelled confusion matrix heat-map."""
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred),
                          labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Legitimate", "Fraud"],
                yticklabels=["Legitimate", "Fraud"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name} (t={threshold:.2f})",
                 fontweight="bold")
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    plt.close(fig)
    return cm


def threshold_analysis(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    thresholds: Optional[Iterable[float]] = None,
) -> pd.DataFrame:
    """Evaluate precision/recall/F1/FP/FN across a threshold grid.

    NOTE: This must be called with VALIDATION probabilities only; the final
    hold-out test set is never used for threshold selection.
    """
    if thresholds is None:
        thresholds = list(THRESHOLD_GRID)
    else:
        thresholds = list(thresholds)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    rows: List[Dict[str, Any]] = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        rows.append({
            "threshold": t, "precision": precision, "recall": recall,
            "f1": f1, "false_positives": fp, "false_negatives": fn,
            "true_positives": tp, "true_negatives": tn,
        })

    frame = pd.DataFrame(rows)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(THRESHOLD_ANALYSIS_CSV, index=False)
    return frame


def select_threshold(
    analysis: pd.DataFrame,
    metric: str = "f1",
) -> float:
    """Pick the best threshold from the validation analysis table."""
    if metric not in analysis.columns:
        raise ValueError(f"Metric '{metric}' not in threshold analysis table.")
    best = analysis.loc[analysis[metric].idxmax()]
    return float(best["threshold"])