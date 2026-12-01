"""Dataset exploratory analysis and visualization utilities."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.data.dataset_loader import CANONICAL_CLASSES, discover_dataset, load_splits
from src.utils.helpers import ensure_dir, resolve_path, save_json


def analyze_dataset(
    dataset_dir: str | Path,
    splits_path: str | Path | None = None,
    output_dir: str | Path = "results",
    classes: list[str] | None = None,
) -> dict[str, Any]:
    """Inspect dataset statistics, generate plots, and save dataset_analysis.json."""
    ordered_classes = classes or CANONICAL_CLASSES
    discovery = discover_dataset(dataset_dir)

    if not discovery["exists"] or not discovery["records"]:
        return {
            "installed": False,
            "dataset_dir": discovery["dataset_dir"],
            "layout": discovery["layout"],
            "total_images": 0,
            "unreadable_count": len(discovery["unreadable_files"]),
            "unmatched_count": len(discovery["unmatched_files"]),
        }

    records = discovery["records"]
    df = pd.DataFrame(records)

    class_counts = {cls: int((df["label"] == cls).sum()) for cls in ordered_classes}
    non_zero_counts = [c for c in class_counts.values() if c > 0]
    imbalance_ratio = (
        round(max(non_zero_counts) / min(non_zero_counts), 3) if non_zero_counts else 0.0
    )

    unique_hashes = int(df["sha256"].nunique())
    exact_duplicates = len(df) - unique_hashes
    formats = Counter(Path(p).suffix.lower() for p in df["filename"])
    modes = Counter(df["mode"].tolist())

    split_breakdown: dict[str, dict[str, int]] = {}
    if splits_path and resolve_path(splits_path).exists():
        splits_df = load_splits(splits_path)
        for split_name in ("train", "val", "test"):
            sub = splits_df[splits_df["split"] == split_name]
            split_breakdown[split_name] = {
                cls: int((sub["label"] == cls).sum()) for cls in ordered_classes
            }

    out_dir = ensure_dir(output_dir)
    dist_plot_path = out_dir / "dataset_class_distribution.png"
    sample_plot_path = out_dir / "dataset_samples.png"

    _plot_class_distribution(class_counts, split_breakdown, dist_plot_path)
    _plot_sample_grid(df, ordered_classes, sample_plot_path)

    summary = {
        "installed": True,
        "dataset_dir": discovery["dataset_dir"],
        "layout": discovery["layout"],
        "total_images": int(len(df)),
        "unique_images": unique_hashes,
        "exact_duplicates": int(exact_duplicates),
        "unreadable_count": len(discovery["unreadable_files"]),
        "unmatched_count": len(discovery["unmatched_files"]),
        "class_counts": class_counts,
        "imbalance_ratio": imbalance_ratio,
        "dimensions": {
            "min_width": int(df["width"].min()),
            "max_width": int(df["width"].max()),
            "mean_width": round(float(df["width"].mean()), 1),
            "min_height": int(df["height"].min()),
            "max_height": int(df["height"].max()),
            "mean_height": round(float(df["height"].mean()), 1),
        },
        "file_formats": dict(formats),
        "color_modes": dict(modes),
        "split_breakdown": split_breakdown,
        "artifacts": {
            "class_distribution_plot": str(dist_plot_path),
            "sample_grid_plot": str(sample_plot_path),
        },
    }
    save_json(summary, out_dir / "dataset_analysis.json")
    return summary


def _plot_class_distribution(
    class_counts: dict[str, int],
    split_breakdown: dict[str, dict[str, int]],
    output_path: Path,
) -> None:
    """Save a bar chart of class counts (stacked by split when available)."""
    labels = list(class_counts.keys())
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)

    if split_breakdown:
        train_vals = [split_breakdown.get("train", {}).get(c, 0) for c in labels]
        val_vals = [split_breakdown.get("val", {}).get(c, 0) for c in labels]
        test_vals = [split_breakdown.get("test", {}).get(c, 0) for c in labels]

        ax.bar(labels, train_vals, label="Train", color="#2563eb")
        ax.bar(labels, val_vals, bottom=train_vals, label="Validation", color="#0ea5e9")
        bottom_test = [t + v for t, v in zip(train_vals, val_vals)]
        ax.bar(labels, test_vals, bottom=bottom_test, label="Test", color="#64748b")
        ax.legend(frameon=False)
        ax.set_title("NEU Steel Surface Defect Distribution by Split", fontsize=12, fontweight="bold")
    else:
        counts = [class_counts[c] for c in labels]
        bars = ax.bar(labels, counts, color="#2563eb")
        for bar, val in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(counts) * 0.015,
                str(val),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_title("NEU Steel Surface Defect Class Distribution", fontsize=12, fontweight="bold")

    ax.set_ylabel("Number of Images")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_sample_grid(df: pd.DataFrame, ordered_classes: list[str], output_path: Path) -> None:
    """Save a 2x3 grid displaying one representative image per defect class."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), dpi=150)
    axes_flat = axes.flatten()

    for idx, cls_name in enumerate(ordered_classes):
        ax = axes_flat[idx]
        subset = df[df["label"] == cls_name]
        if subset.empty:
            ax.text(0.5, 0.5, f"{cls_name}\n(No samples)", ha="center", va="center")
            ax.axis("off")
            continue

        sample_path = resolve_path(subset.iloc[0]["filepath"])
        with Image.open(sample_path) as img:
            rgb = img.convert("RGB")
            ax.imshow(rgb)
        ax.set_title(f"{cls_name} (n={len(subset)})", fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Representative Samples per Surface Defect Class", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
