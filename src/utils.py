"""Shared utilities for data prep, evaluation, and plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", palette="muted")


def save_fig(fig: plt.Figure, name: str, dpi: int = 140) -> Path:
    """Save a figure under outputs/ and return its path."""
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Regression metrics & plots
# ---------------------------------------------------------------------------

def regression_metrics(y_true, y_pred) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def plot_actual_vs_predicted(y_true, y_pred, title: str, filename: str) -> Path:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.45, edgecolor="k", linewidth=0.3, s=35)
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    ax.plot([lo, hi], [lo, hi], "r--", lw=2, label="Perfect prediction")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    ax.legend()
    return save_fig(fig, filename)


def plot_residuals(y_true, y_pred, title: str, filename: str) -> Path:
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].scatter(y_pred, residuals, alpha=0.45, edgecolor="k", linewidth=0.3, s=35)
    axes[0].axhline(0, color="r", linestyle="--", lw=2)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual (Actual − Predicted)")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].hist(residuals, bins=35, edgecolor="white", color="#4C72B0")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")

    fig.suptitle(title, y=1.02, fontsize=13)
    fig.tight_layout()
    return save_fig(fig, filename)


def plot_feature_importance(
    names: list[str],
    importances: np.ndarray,
    title: str,
    filename: str,
    top_n: int = 12,
) -> Path:
    order = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        x=importances[order],
        y=np.array(names)[order],
        hue=np.array(names)[order],
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.set_title(title)
    return save_fig(fig, filename)


# ---------------------------------------------------------------------------
# Classification metrics & plots
# ---------------------------------------------------------------------------

def classification_metrics(y_true, y_pred, y_prob=None) -> dict[str, float]:
    metrics: dict[str, float] = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
    return metrics


def plot_confusion_matrix(
    y_true,
    y_pred,
    labels: list[str],
    title: str,
    filename: str,
) -> Path:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    return save_fig(fig, filename)


def plot_roc_curves(
    curves: list[tuple[str, np.ndarray, np.ndarray, float]],
    title: str,
    filename: str,
) -> Path:
    """curves: list of (name, y_true, y_prob, auc)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, y_true, y_prob, auc in curves:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    return save_fig(fig, filename)


def metrics_table(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Build a neat comparison DataFrame from {model: {metric: value}}."""
    df = pd.DataFrame(rows).T
    return df.round(4)


def print_section(title: str) -> None:
    bar = "=" * 72
    print(f"\n{bar}\n  {title}\n{bar}")
