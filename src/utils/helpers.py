"""Shared utilities for configuration, paths, reproducibility, and runtime checks."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is in requirements.txt
    yaml = None


LOGGER_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

CANONICAL_CLASSES: list[str] = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted Surface",
    "Rolled-in Scale",
    "Scratches",
]


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOGGER_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def get_project_root() -> Path:
    """Return the VisionInspect repository root directory."""
    # src/utils/helpers.py -> parents[2] is the project root
    return Path(__file__).resolve().parents[2]


def resolve_path(path_value: str | Path) -> Path:
    """Resolve a relative path against the repository root, or keep absolute paths."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return get_project_root() / path


def ensure_dir(path_value: str | Path) -> Path:
    """Ensure a directory exists and return its Path."""
    path = resolve_path(path_value)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from config/config.yaml."""
    target = resolve_path(config_path) if config_path else get_project_root() / "config" / "config.yaml"
    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")

    if yaml is None:
        raise ImportError(
            "PyYAML is required to load config/config.yaml. Install it with: pip install PyYAML"
        )

    with target.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid configuration structure in {target}")
    return data


def save_json(data: Any, output_path: str | Path) -> Path:
    """Write data cleanly as UTF-8 JSON, creating parent directories if needed."""
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    return path


def load_json(input_path: str | Path) -> Any:
    """Read a JSON file from disk."""
    path = resolve_path(input_path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def set_global_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and TensorFlow (if available).

    Note: Full GPU determinism is not guaranteed across all TensorFlow operations,
    but fixing these seeds keeps dataset splitting and weight initialization reproducible.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def check_tensorflow_availability() -> tuple[bool, str]:
    """Check whether TensorFlow can be imported and return a diagnostic message."""
    try:
        import tensorflow as tf

        return True, f"TensorFlow {tf.__version__} available ({platform.machine()})."
    except Exception as exc:
        arch = platform.machine()
        hint = ""
        if platform.system() == "Windows" and "ARM" in arch.upper():
            hint = (
                " Official TensorFlow PyPI wheels do not support native Windows ARM64, and "
                "Windows Application Control may block compiled Python extensions on the Windows host. "
                "Run VisionInspect inside WSL2 Ubuntu ARM64 (Python 3.12) as documented in "
                "docs/ENVIRONMENT_SETUP.md."
            )
        return False, f"TensorFlow unavailable ({type(exc).__name__}: {exc}).{hint}"


def get_available_models(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Inspect models/saved/ and return metadata for configured VisionInspect models."""
    training_cfg = config.get("training", {})
    candidates = [
        {
            "key": "cnn",
            "display_name": "Custom CNN (From Scratch)",
            "model_type": "cnn",
            "path": resolve_path(training_cfg["cnn"]["model_path"]),
            "history_path": resolve_path(training_cfg["cnn"]["history_path"]),
        },
        {
            "key": "resnet50",
            "display_name": "ResNet50 (Transfer Learning)",
            "model_type": "resnet50",
            "path": resolve_path(training_cfg["resnet50"]["model_path"]),
            "history_path": resolve_path(training_cfg["resnet50"]["history_path"]),
        },
        {
            "key": "resnet50_finetuned",
            "display_name": "ResNet50 (Fine-Tuned)",
            "model_type": "resnet50",
            "path": resolve_path(training_cfg["fine_tuning"]["model_path"]),
            "history_path": resolve_path(training_cfg["fine_tuning"]["history_path"]),
        },
    ]
    for item in candidates:
        item["exists"] = item["path"].exists()
        item["history_exists"] = item["history_path"].exists()
    return candidates


def get_defect_metadata() -> dict[str, dict[str, str]]:
    """Return industrial reference metadata for the six NEU steel surface defect classes."""
    return {
        "Crazing": {
            "code": "Cr",
            "visual_pattern": "Fine, interconnected network of hairline cracks across the steel surface.",
            "typical_cause": "Thermal stress, uneven cooling, or excessive rolling tension.",
            "inspection_note": "Often low-contrast under uneven lighting; inspect fine network texture.",
        },
        "Inclusion": {
            "code": "In",
            "visual_pattern": "Dark or elongated non-metallic spots or streaks embedded in the strip.",
            "typical_cause": "Non-metallic slag or oxide particles trapped during casting/rolling.",
            "inspection_note": "Can appear as isolated spots or linear clusters along the rolling direction.",
        },
        "Patches": {
            "code": "Pa",
            "visual_pattern": "Irregular, mottled surface zones with localized brightness or roughness shifts.",
            "typical_cause": "Localized scale residue, roll wear, or lubrication contamination.",
            "inspection_note": "Covers broader regions than inclusions with varied boundary contrast.",
        },
        "Pitted Surface": {
            "code": "PS",
            "visual_pattern": "Small, scattered cavities or pinholes creating a speckled, rough texture.",
            "typical_cause": "Corrosion, gas entrapment, or scale pressed into and detached from the strip.",
            "inspection_note": "High-frequency local texture; may resemble crazing at low resolution.",
        },
        "Rolled-in Scale": {
            "code": "RS",
            "visual_pattern": "Flattened, fish-scale or patchy dark oxide layers pressed into the steel.",
            "typical_cause": "Incomplete descaling prior to hot rolling.",
            "inspection_note": "Distinct layered or flaky morphology pressed along the rolling axis.",
        },
        "Scratches": {
            "code": "Sc",
            "visual_pattern": "Sharp, bright or dark linear grooves running straight or diagonally.",
            "typical_cause": "Mechanical abrasion from guides, rollers, or handling equipment.",
            "inspection_note": "Strong directional edges; check length and depth severity.",
        },
    }
