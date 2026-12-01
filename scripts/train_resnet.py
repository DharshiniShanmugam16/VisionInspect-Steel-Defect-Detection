"""CLI script to train the ResNet50 transfer learning model (and optional fine-tuning)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.fine_tune import fine_tune_resnet50
from src.models.train import train_model
from src.utils.helpers import get_logger, load_config

logger = get_logger("train_resnet")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train VisionInspect ResNet50 transfer model.")
    parser.add_argument("--epochs", type=int, default=None, help="Override Stage-1 epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument(
        "--weights",
        type=str,
        default="imagenet",
        choices=["imagenet", "none"],
        help="Pretrained weights mode ('imagenet' or 'none').",
    )
    parser.add_argument(
        "--weights-path",
        type=str,
        default=None,
        help="Optional local path to downloaded ResNet50 notop .h5 weights.",
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Run Stage-2 fine-tuning on top ResNet50 layers after Stage-1 completes.",
    )
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=None,
        help="Override Stage-2 fine-tuning epochs.",
    )
    args = parser.parse_args()

    config = load_config()
    weights_arg = None if args.weights == "none" else args.weights

    try:
        stage1 = train_model(
            model_choice="resnet50",
            config=config,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            weights=weights_arg,
            weights_path=args.weights_path,
        )
        print(
            f"\nResNet50 Stage-1 training finished ({stage1['epochs_completed']} epochs). "
            f"Saved to {stage1['model_path']}"
        )

        if args.fine_tune:
            stage2 = fine_tune_resnet50(
                config=config,
                epochs_override=args.fine_tune_epochs,
                batch_size_override=args.batch_size,
            )
            print(
                f"ResNet50 Stage-2 fine-tuning finished ({stage2['epochs_completed']} epochs). "
                f"Saved to {stage2['model_path']}"
            )
    except Exception as exc:
        logger.error("ResNet50 training stopped: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
