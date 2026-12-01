"""Dataset discovery, validation, deduplication, and stratified splitting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.utils.helpers import CANONICAL_CLASSES, get_logger, get_project_root, resolve_path

logger = get_logger(__name__)

SUPPORTED_IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Map normalized tokens (lowercase, spaces/underscores/hyphens collapsed) to canonical class names.
_CLASS_ALIASES: dict[str, str] = {
    "crazing": "Crazing",
    "cr": "Crazing",
    "inclusion": "Inclusion",
    "in": "Inclusion",
    "patches": "Patches",
    "pa": "Patches",
    "pittedsurface": "Pitted Surface",
    "ps": "Pitted Surface",
    "rolledinscale": "Rolled-in Scale",
    "rs": "Rolled-in Scale",
    "scratches": "Scratches",
    "sc": "Scratches",
}

_FILENAME_PREFIX_MAP: dict[str, str] = {
    "cr": "Crazing",
    "in": "Inclusion",
    "pa": "Patches",
    "ps": "Pitted Surface",
    "rs": "Rolled-in Scale",
    "sc": "Scratches",
}


def get_class_mappings(classes: list[str] | None = None) -> tuple[dict[str, int], dict[int, str]]:
    """Return deterministic class_to_idx and idx_to_class dictionaries."""
    ordered = classes or CANONICAL_CLASSES
    class_to_idx = {name: idx for idx, name in enumerate(ordered)}
    idx_to_class = {idx: name for idx, name in enumerate(ordered)}
    return class_to_idx, idx_to_class


def normalize_class_name(raw_name: str) -> str | None:
    """Normalize a folder name, label string, or code into one of the six canonical classes."""
    if not raw_name:
        return None
    cleaned = "".join(ch for ch in raw_name.strip().lower() if ch.isalnum())
    return _CLASS_ALIASES.get(cleaned)


def infer_class_from_filename(filename: str) -> str | None:
    """Infer class from standard NEU filename prefixes such as 'Cr_1.bmp' or 'PS_12.jpg'."""
    stem = Path(filename).stem
    prefix = stem.split("_")[0].split("-")[0].strip().lower()
    if prefix in _FILENAME_PREFIX_MAP:
        return _FILENAME_PREFIX_MAP[prefix]

    # Also handle prefixes like 'crazing_1.jpg' or 'pitted_surface_2.jpg'
    for alias, canonical in _CLASS_ALIASES.items():
        if len(alias) > 2 and stem.lower().replace("_", "").replace("-", "").startswith(alias):
            return canonical
    return None


def compute_file_hash(filepath: Path) -> str:
    """Compute SHA-256 hash of a file to identify exact duplicate images."""
    hasher = hashlib.sha256()
    with filepath.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_image_file(filepath: Path) -> tuple[bool, tuple[int, int] | None, str | None]:
    """Verify an image file is readable and return (is_valid, (width, height), mode)."""
    try:
        with Image.open(filepath) as img:
            img.verify()
        with Image.open(filepath) as img:
            width, height = img.size
            mode = img.mode
        return True, (width, height), mode
    except (UnidentifiedImageError, OSError, ValueError):
        return False, None, None


def _discover_from_csv(dataset_dir: Path, csv_path: Path) -> list[dict[str, Any]]:
    """Load image records from a labels.csv / metadata.csv manifest."""
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}
    path_col = cols.get("filepath") or cols.get("filename") or cols.get("image") or cols.get("file")
    label_col = cols.get("label") or cols.get("class") or cols.get("category")
    if not path_col or not label_col:
        raise ValueError(
            f"{csv_path} must contain filename/filepath and label/class columns. Found: {list(df.columns)}"
        )

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        raw_file = Path(str(row[path_col]))
        img_path = raw_file if raw_file.is_absolute() else dataset_dir / raw_file
        canonical = normalize_class_name(str(row[label_col]))
        if img_path.exists() and canonical:
            records.append({"abs_path": img_path, "label": canonical})
    return records


def discover_dataset(dataset_dir: str | Path) -> dict[str, Any]:
    """Scan dataset_dir for NEU steel surface images across supported directory layouts.

    Returns a dictionary containing valid records, unreadable paths, and layout metadata.
    """
    root_dir = resolve_path(dataset_dir)
    if not root_dir.exists():
        return {
            "exists": False,
            "dataset_dir": str(root_dir),
            "layout": "missing",
            "records": [],
            "unreadable_files": [],
            "unmatched_files": [],
        }

    candidates: list[dict[str, Any]] = []
    layout = "unknown"

    # 1. Check for explicit CSV manifest first if present.
    for csv_name in ("labels.csv", "metadata.csv"):
        csv_file = root_dir / csv_name
        if csv_file.exists():
            candidates = _discover_from_csv(root_dir, csv_file)
            layout = f"csv ({csv_name})"
            break

    # 2. Walk directory tree and infer class from parent directory or filename prefix.
    unmatched_files: list[str] = []
    if not candidates:
        all_files = sorted(
            p
            for p in root_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        folder_matched = 0
        prefix_matched = 0
        for file_path in all_files:
            # Check parent folders up to dataset_dir for a class name.
            rel_parts = file_path.relative_to(root_dir).parts[:-1]
            label = None
            for part in reversed(rel_parts):
                label = normalize_class_name(part)
                if label is not None:
                    folder_matched += 1
                    break

            if label is None:
                label = infer_class_from_filename(file_path.name)
                if label is not None:
                    prefix_matched += 1

            if label is not None:
                candidates.append({"abs_path": file_path, "label": label})
            else:
                unmatched_files.append(str(file_path))

        if folder_matched and not prefix_matched:
            layout = "class_subfolders"
        elif prefix_matched and not folder_matched:
            layout = "flat_filename_prefix"
        elif folder_matched or prefix_matched:
            layout = "mixed"

    project_root = get_project_root()
    valid_records: list[dict[str, Any]] = []
    unreadable_files: list[str] = []

    for item in candidates:
        img_path: Path = item["abs_path"]
        is_valid, size, mode = verify_image_file(img_path)
        if not is_valid or size is None:
            unreadable_files.append(str(img_path))
            continue

        try:
            rel_path = img_path.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            rel_path = str(img_path.resolve())

        valid_records.append(
            {
                "filepath": rel_path,
                "filename": img_path.name,
                "label": item["label"],
                "width": size[0],
                "height": size[1],
                "mode": mode,
                "sha256": compute_file_hash(img_path),
            }
        )

    return {
        "exists": True,
        "dataset_dir": str(root_dir),
        "layout": layout,
        "records": valid_records,
        "unreadable_files": unreadable_files,
        "unmatched_files": unmatched_files,
    }


def create_stratified_splits(
    records: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    deduplicate_exact: bool = True,
    classes: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate exact image hashes and create stratified train/val/test splits.

    Deduplicating exact hashes before splitting prevents identical image bytes from
    appearing in both training and evaluation splits.
    """
    if not records:
        raise ValueError("Cannot create splits from an empty dataset.")

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}.")

    df = pd.DataFrame(records)
    raw_count = len(df)
    duplicates_removed = 0

    if deduplicate_exact and "sha256" in df.columns:
        df = df.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
        duplicates_removed = raw_count - len(df)

    class_to_idx, _ = get_class_mappings(classes)
    df["label_idx"] = df["label"].map(class_to_idx)
    if df["label_idx"].isna().any():
        unknown = df[df["label_idx"].isna()]["label"].unique().tolist()
        raise ValueError(f"Found unexpected class labels: {unknown}")
    df["label_idx"] = df["label_idx"].astype(int)

    # First split: train vs (val + test)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["label_idx"],
        random_state=random_seed,
    )

    # Second split: val vs test
    relative_test_ratio = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label_idx"],
        random_state=random_seed,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    combined = combined.sort_values(["split", "label_idx", "filepath"]).reset_index(drop=True)

    summary = {
        "raw_valid_images": raw_count,
        "exact_duplicates_removed": duplicates_removed,
        "final_unique_images": len(combined),
        "split_counts": combined["split"].value_counts().to_dict(),
        "class_counts": combined["label"].value_counts().to_dict(),
        "random_seed": random_seed,
    }
    return combined, summary


def save_splits(df: pd.DataFrame, splits_path: str | Path) -> Path:
    """Save split manifest DataFrame to CSV."""
    target = resolve_path(splits_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def load_splits(splits_path: str | Path) -> pd.DataFrame:
    """Load an existing splits.csv manifest."""
    target = resolve_path(splits_path)
    if not target.exists():
        raise FileNotFoundError(
            f"Split manifest not found at {target}. Run 'python scripts/prepare_dataset.py' first."
        )
    return pd.read_csv(target)


def compute_balanced_class_weights(label_indices: np.ndarray | list[int]) -> dict[int, float]:
    """Compute balanced class weights to mitigate any class imbalance during training."""
    y = np.asarray(label_indices, dtype=int)
    unique_classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=unique_classes, y=y)
    return {int(cls): float(w) for cls, w in zip(unique_classes, weights)}
