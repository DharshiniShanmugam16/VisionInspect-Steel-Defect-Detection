"""CLI script to train the Custom CNN model from scratch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train import train_model
from src.utils.helpers import get_logger, load_config

logger = get_logger("train_cnn")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train VisionInspect Custom CNN model.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    args = parser.parse_args()

    config = load_config()
    try:
        result = train_model(
            model_choice="cnn",
            config=config,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
        )
    except Exception as exc:
        logger.error("CNN training stopped: %s", exc)
        return 1

    print(
        f"\nCustom CNN training finished ({result['epochs_completed']} epochs). "
        f"Saved to {result['model_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
