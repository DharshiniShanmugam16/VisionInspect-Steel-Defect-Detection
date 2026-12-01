"""Classification evaluation metrics and comparison visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.utils.helpers import resolve_path


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    class_names: list[str],
) -> dict[str, Any]:
    """Calculate multiclass evaluation metrics from true and predicted class indices.

    Computes both macro-averaged (equal weight per class) and weighted-averaged
    (weighted by class support) precision, recall, and F1-score.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_t, y_p))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_t, y_p, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_t, y_p, labels=labels, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_t,
        y_p,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_t,
        y_p,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )

    cm = confusion_matrix(y_t, y_p, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums != 0,
    )

    per_class = {
        cls: {
            "precision": round(float(report_dict[cls]["precision"]), 4),
            "recall": round(float(report_dict[cls]["recall"]), 4),
            "f1_score": round(float(report_dict[cls]["f1-score"]), 4),
            "support": int(report_dict[cls]["support"]),
        }
        for cls in class_names
    }

    return {
        "num_samples": int(len(y_t)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_normalized, 4).tolist(),
        "classification_report_text": report_text,
    }


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: list[str],
    title: str,
    output_path: str | Path,
) -> Path:
    """Render and save a labeled confusion matrix heatmap."""
    target = resolve_path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(cm, dtype=int)

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=150)
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Class",
        xlabel="Predicted Class",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{matrix[i, j]}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > thresh else "#0f172a",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return target


def plot_model_comparison(
    model_metrics: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save a grouped bar chart comparing Accuracy, Macro Precision, Recall, and F1."""
    target = resolve_path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    metric_keys = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1"),
    ]
    model_names = list(model_metrics.keys())
    x = np.arange(len(metric_keys))
    width = 0.72 / max(1, len(model_names))
    palette = ["#2563eb", "#0ea5e9", "#16a34a", "#f59e0b"]

    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
    for idx, model_name in enumerate(model_names):
        vals = [float(model_metrics[model_name].get(k, 0.0)) for k, _ in metric_keys]
        offset = (idx - (len(model_names) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=model_name,
            color=palette[idx % len(palette)],
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Test Split)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return target


def plot_training_comparison(
    histories: dict[str, dict[str, list[float]]],
    output_path: str | Path,
) -> Path:
    """Save side-by-side validation loss and validation accuracy comparison across models."""
    target = resolve_path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    palette = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    for idx, (label, hist) in enumerate(histories.items()):
        color = palette[idx % len(palette)]
        epochs = range(1, len(hist.get("val_loss", hist.get("loss", []))) + 1)
        if "val_loss" in hist:
            ax1.plot(epochs, hist["val_loss"], label=label, color=color, linewidth=2)
        if "val_accuracy" in hist:
            ax2.plot(epochs, hist["val_accuracy"], label=label, color=color, linewidth=2)

    ax1.set_title("Validation Loss Comparison")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(frameon=False)

    ax2.set_title("Validation Accuracy Comparison")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(frameon=False)

    fig.suptitle("Training Progression Across Models", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return target
