"""CLI script to validate the NEU dataset, deduplicate exact hashes, and create stratified splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_loader import create_stratified_splits, discover_dataset, save_splits
from src.utils.helpers import get_logger, load_config

logger = get_logger("prepare_dataset")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and split the NEU Surface Defect dataset.")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Override dataset directory.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    args = parser.parse_args()

    config = load_config()
    ds_cfg = config["dataset"]
    dataset_dir = args.dataset_dir or ds_cfg["raw_dir"]
    seed = int(args.seed if args.seed is not None else ds_cfg["random_seed"])

    logger.info("Scanning dataset directory: %s", dataset_dir)
    discovery = discover_dataset(dataset_dir)

    if not discovery["exists"] or not discovery["records"]:
        logger.error("No valid dataset images found in '%s'.", discovery["dataset_dir"])
        print(
            "\nDataset Setup Instructions:\n"
            "1. Download the NEU Surface Defect Database (6 classes: Crazing, Inclusion, Patches,\n"
            "   Pitted Surface, Rolled-in Scale, Scratches) from Kaggle or the official NEU release.\n"
            "2. Extract images into data/dataset/ (see data/README.md for supported layouts).\n"
            "3. Re-run: python scripts/prepare_dataset.py\n"
        )
        return 1

    if discovery["unreadable_files"]:
        logger.warning("Skipped %d unreadable/corrupted image files.", len(discovery["unreadable_files"]))
    if discovery["unmatched_files"]:
        logger.warning("Skipped %d files whose class could not be inferred.", len(discovery["unmatched_files"]))

    ratios = ds_cfg["split_ratios"]
    splits_df, summary = create_stratified_splits(
        records=discovery["records"],
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        random_seed=seed,
        deduplicate_exact=bool(ds_cfg.get("deduplicate_exact", True)),
        classes=ds_cfg["classes"],
    )
    saved_path = save_splits(splits_df, ds_cfg["splits_file"])

    print("\nDataset Preparation Summary")
    print("=" * 40)
    print(f"Detected layout         : {discovery['layout']}")
    print(f"Valid raw images        : {summary['raw_valid_images']}")
    print(f"Exact duplicates removed: {summary['exact_duplicates_removed']}")
    print(f"Unique images retained  : {summary['final_unique_images']}")
    print(f"Split counts            : {summary['split_counts']}")
    print(f"Class counts            : {summary['class_counts']}")
    print(f"Saved split manifest    : {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
