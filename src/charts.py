"""Matplotlib chart builders for the Streamlit UI.

Every figure is built from data that actually exists in the project
(``data/raw/creditcard.csv`` or the CSVs written by ``src/train.py``).
No chart is decorative and no value is fabricated. Matplotlib is used
because it is the plotting library already installed for this project.

All functions return a ``Figure``; the caller is responsible for closing it.
"""

from __future__ import annotations

from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.styles import (
    BORDER,
    CARD,
    DANGER,
    PRIMARY,
    SECONDARY,
    SUCCESS,
    TEXT,
    TEXT_SECONDARY,
    WARNING,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Inter", "Arial", "DejaVu Sans"],
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.facecolor": CARD,
    "axes.facecolor": CARD,
    "savefig.facecolor": CARD,
})

LEGIT_COLOR = SECONDARY
FRAUD_COLOR = DANGER


def _style_axes(ax) -> None:
    """Apply the shared flat chart style: no gradients, no 3D, no chartjunk."""
    ax.set_facecolor(CARD)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=BORDER, linewidth=0.8, alpha=0.8)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BORDER)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def class_distribution_figure(n_legit: int, n_fraud: int):
    """Bar chart of legitimate vs fraudulent transaction counts (log scale)."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    labels = ["Legitimate", "Fraud"]
    counts = [n_legit, n_fraud]
    bars = ax.bar(labels, counts, color=[LEGIT_COLOR, FRAUD_COLOR], width=0.5)
    ax.set_yscale("log")
    ax.set_title("Fraud vs Legitimate Transactions")
    ax.set_ylabel("Transactions (log scale)")
    for bar, value in zip(bars, counts):
        ax.annotate(f"{value:,}", (bar.get_x() + bar.get_width() / 2, value),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=9, color=TEXT)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def amount_histogram_figure(amounts: pd.Series, clip_quantile: float = 0.99):
    """Histogram of transaction amounts, clipped at the given quantile."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cap = float(amounts.quantile(clip_quantile))
    clipped = amounts[amounts <= cap]
    ax.hist(clipped, bins=40, color=PRIMARY, edgecolor=CARD, linewidth=0.4)
    ax.set_title("Transaction Amount Distribution")
    ax.set_xlabel(f"Amount (clipped at {clip_quantile:.0%} = {cap:,.0f})")
    ax.set_ylabel("Transactions")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def amount_by_class_figure(frame: pd.DataFrame,
                           amount_column: str = "Amount",
                           target_column: str = "Class",
                           clip_quantile: float = 0.99):
    """Amount distribution split by true class (legitimate vs fraud)."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cap = float(frame[amount_column].quantile(clip_quantile))
    legit = frame.loc[frame[target_column] == 0, amount_column]
    fraud = frame.loc[frame[target_column] == 1, amount_column]
    bins = np.linspace(0, cap, 41)
    ax.hist(legit[legit <= cap], bins=bins, color=LEGIT_COLOR, alpha=0.75,
            label=f"Legitimate (n={len(legit):,})", edgecolor=CARD,
            linewidth=0.3)
    ax.hist(fraud[fraud <= cap], bins=bins, color=FRAUD_COLOR, alpha=0.85,
            label=f"Fraud (n={len(fraud):,})", edgecolor=CARD, linewidth=0.3)
    ax.set_title("Transaction Amount by Class")
    ax.set_xlabel(f"Amount (clipped at {clip_quantile:.0%})")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def time_activity_figure(frame: pd.DataFrame, time_column: str = "Time",
                         target_column: str = "Class"):
    """Transactions per hour of the recorded period, split by class."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    hours = frame[time_column] / 3600.0
    bins = np.linspace(0, float(hours.max()), 49)
    legit_hours = hours[frame[target_column] == 0]
    fraud_hours = hours[frame[target_column] == 1]
    ax.hist(legit_hours, bins=bins, color=LEGIT_COLOR, alpha=0.7,
            label="Legitimate", edgecolor=CARD, linewidth=0.3)
    ax.hist(fraud_hours, bins=bins, color=FRAUD_COLOR, alpha=0.9,
            label="Fraud", edgecolor=CARD, linewidth=0.3)
    ax.set_title("Transactions over Time")
    ax.set_xlabel("Hours since first transaction in dataset")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def confusion_matrix_figure(values, labels=("Legitimate", "Fraud"),
                            title: str = ""):
    """Annotated confusion-matrix heatmap from real counts."""
    matrix = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    image = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    if title:
        ax.set_title(title)
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{int(matrix[row, col]):,}", ha="center",
                    va="center", fontsize=10,
                    color=CARD if matrix[row, col] > threshold else TEXT)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.tick_params(colors=TEXT_SECONDARY)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(
        colors=TEXT_SECONDARY, labelsize=8)
    fig.tight_layout()
    return fig


def roc_curve_figure(curves: pd.DataFrame, model_column: str = "model",
                     fpr_column: str = "fpr", tpr_column: str = "tpr"):
    """ROC curves for every model, from reports/roc_curves.csv."""
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    colors = [PRIMARY, SECONDARY, SUCCESS, WARNING]
    for index, (name, group) in enumerate(curves.groupby(model_column)):
        ax.plot(group[fpr_column], group[tpr_column], linewidth=1.8,
                color=colors[index % len(colors)], label=str(name))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0,
            color=TEXT_SECONDARY, label="No-skill baseline")
    ax.set_title("ROC Curve (Validation Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(frameon=False, loc="lower right")
    _style_axes(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def pr_curve_figure(curves: pd.DataFrame, model_column: str = "model",
                    recall_column: str = "recall",
                    precision_column: str = "precision",
                    baseline: Optional[float] = None):
    """Precision-Recall curves, from reports/pr_curves.csv."""
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    colors = [PRIMARY, SECONDARY, SUCCESS, WARNING]
    for index, (name, group) in enumerate(curves.groupby(model_column)):
        ax.plot(group[recall_column], group[precision_column], linewidth=1.8,
                color=colors[index % len(colors)], label=str(name))
    if baseline is not None:
        ax.axhline(baseline, linestyle="--", linewidth=1.0,
                   color=TEXT_SECONDARY,
                   label=f"No-skill ({baseline:.4%})")
    ax.set_title("Precision-Recall Curve (Validation Set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(frameon=False, loc="upper right")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def threshold_analysis_figure(analysis: pd.DataFrame, saved_threshold: float,
                              threshold_column: str = "threshold"):
    """Precision / Recall / F1 as a function of the decision threshold."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    series = [("precision", PRIMARY), ("recall", SECONDARY), ("f1", SUCCESS)]
    for column, color in series:
        if column in analysis.columns:
            ax.plot(analysis[threshold_column], analysis[column], marker="o",
                    markersize=3.2, linewidth=1.6, color=color,
                    label=column.capitalize())
    ax.axvline(saved_threshold, color=DANGER, linestyle="--", linewidth=1.2,
               label=f"Saved threshold ({saved_threshold:.2f})")
    ax.set_title("Metrics vs Decision Threshold (Validation Set)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.02)
    ax.legend(frameon=False, loc="lower left")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def model_comparison_figure(comparison: pd.DataFrame, metric: str,
                            model_column: str = "model"):
    """Bar chart comparing one metric across the trained models."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    data = comparison[[model_column, metric]].dropna()
    bars = ax.bar(data[model_column], data[metric],
                  color=[PRIMARY, SECONDARY, SUCCESS][:len(data)], width=0.45)
    for bar, value in zip(bars, data[metric]):
        ax.annotate(f"{value:.4f}", (bar.get_x() + bar.get_width() / 2, value),
                    textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=9, color=TEXT)
    title = metric.replace('_', '-').upper()
    ax.set_title(f"{title} by Model (Validation Set)")
    ax.set_xlabel("")
    ax.set_ylabel(metric.replace("_", "-").upper())
    _style_axes(ax)
    fig.tight_layout()
    return fig


def feature_importance_figure(importance: pd.DataFrame, top_n: int = 10):
    """Horizontal bar chart of the top model-influencing features."""
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.barh(top["feature"], top["importance"], color=SECONDARY, height=0.6)
    ax.set_title(f"Top {len(top)} Model-Influencing Features")
    ax.set_xlabel("Attribution magnitude (model output, not causation)")
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=BORDER, linewidth=0.8, alpha=0.8)
    fig.tight_layout()
    return fig


def show(fig) -> None:
    """Render a matplotlib figure in Streamlit and release it afterwards."""
    import streamlit as st

    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


