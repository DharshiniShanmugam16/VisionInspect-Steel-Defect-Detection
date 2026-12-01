"""CLI script to run single-image inference, Grad-CAM, and export PDF/CSV/JSON reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.gradcam import compute_gradcam_heatmap, overlay_gradcam_heatmap
from src.models.inference import DefectPredictor
from src.utils.helpers import get_available_models, get_logger, load_config
from src.utils.reporting import create_report_payload, save_report_files

logger = get_logger("generate_sample_report")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CLI inspection and generate PDF/CSV/JSON reports.")
    parser.add_argument("--image", required=True, help="Path to an input steel surface image.")
    parser.add_argument(
        "--model",
        default="resnet50",
        choices=["cnn", "resnet50", "resnet50_finetuned"],
        help="Which trained model key to run.",
    )
    parser.add_argument("--no-gradcam", action="store_true", help="Disable Grad-CAM overlay generation.")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        logger.error("Input image not found: %s", image_path)
        return 1

    config = load_config()
    model_lookup = {m["key"]: m for m in get_available_models(config)}
    model_meta = model_lookup[args.model]
    if not model_meta["exists"]:
        logger.error(
            "Model '%s' is not trained yet (missing %s).",
            model_meta["display_name"],
            model_meta["path"],
        )
        return 1

    try:
        predictor = DefectPredictor.from_file(
            model_path=model_meta["path"],
            model_name=model_meta["display_name"],
            model_type=model_meta["model_type"],
            class_names=config["dataset"]["classes"],
            image_size=tuple(int(x) for x in config["dataset"]["image_size"]),
        )
        result = predictor.predict(image_path)

        overlay_rgb = None
        gradcam_layer = None
        if not args.no_gradcam:
            preferred = (
                config["explainability"]["resnet_target_layer"]
                if model_meta["model_type"] == "resnet50"
                else config["explainability"]["cnn_target_layer"]
            )
            heatmap, gradcam_layer = compute_gradcam_heatmap(
                model=predictor.model,
                preprocessed_batch=result["preprocessed_batch"],
                class_index=result["predicted_index"],
                target_layer_name=preferred,
            )
            _, overlay_rgb = overlay_gradcam_heatmap(
                original_rgb=result["original_rgb"],
                heatmap=heatmap,
                alpha=float(config["explainability"].get("gradcam_alpha", 0.45)),
            )

        report = create_report_payload(
            filename=image_path.name,
            model_name=result["model_name"],
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            image_width=result["image_width"],
            image_height=result["image_height"],
            gradcam_layer=gradcam_layer,
        )
        saved = save_report_files(
            report=report,
            output_dir=config["reports"]["output_dir"],
            stem=f"report_{image_path.stem}_{args.model}",
            original_rgb=result["original_rgb"],
            gradcam_overlay_rgb=overlay_rgb,
        )
    except Exception as exc:
        logger.error("Failed to generate report: %s", exc)
        return 1

    print(f"\nPredicted Class : {result['predicted_class']} ({result['confidence'] * 100:.2f}%)")
    print(f"Generated Files : { {k: str(v) for k, v in saved.items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
