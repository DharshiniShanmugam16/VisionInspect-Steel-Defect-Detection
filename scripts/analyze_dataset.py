"""CLI script to analyze dataset statistics and generate distribution & sample plots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_analysis import analyze_dataset
from src.utils.helpers import get_logger, load_config, resolve_path

logger = get_logger("analyze_dataset")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze NEU dataset and export summary plots.")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Override dataset directory.")
    args = parser.parse_args()

    config = load_config()
    ds_cfg = config["dataset"]
    dataset_dir = args.dataset_dir or ds_cfg["raw_dir"]
    splits_path = ds_cfg["splits_file"]

    summary = analyze_dataset(
        dataset_dir=dataset_dir,
        splits_path=splits_path if resolve_path(splits_path).exists() else None,
        output_dir=config["evaluation"]["results_dir"],
        classes=ds_cfg["classes"],
    )

    if not summary.get("installed"):
        logger.error("Dataset not installed in '%s'. See data/README.md.", summary["dataset_dir"])
        return 1

    print("\nDataset Analysis Summary")
    print("=" * 40)
    print(f"Total images     : {summary['total_images']}")
    print(f"Unique images    : {summary['unique_images']}")
    print(f"Exact duplicates : {summary['exact_duplicates']}")
    print(f"Imbalance ratio  : {summary['imbalance_ratio']}x")
    print(f"Dimensions       : {summary['dimensions']}")
    print(f"Class counts     : {summary['class_counts']}")
    print(f"Saved plots      : {summary['artifacts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
