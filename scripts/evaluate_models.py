"""CLI script to evaluate all trained models on the held-out test split."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate import evaluate_models
from src.utils.helpers import get_logger, load_config

logger = get_logger("evaluate_models")


def main() -> int:
    config = load_config()
    try:
        summary = evaluate_models(config)
    except Exception as exc:
        logger.error("Evaluation stopped: %s", exc)
        return 1

    print("\nModel Evaluation Summary (Test Split)")
    print("=" * 60)
    for name, metrics in summary["models"].items():
        print(
            f"{name:30s} | Acc: {metrics['accuracy']:.4f} | "
            f"Macro F1: {metrics['macro_f1']:.4f} | "
            f"Weighted F1: {metrics['weighted_f1']:.4f}"
        )
    print(f"\nFull JSON summary saved to: {config['evaluation']['summary_file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
