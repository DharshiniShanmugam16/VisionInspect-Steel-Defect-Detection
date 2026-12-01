"""End-to-end test-set evaluation and comparison for all trained models."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np

from src.data.dataset_loader import CANONICAL_CLASSES, load_splits
from src.data.preprocessing import create_tf_dataset
from src.evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_training_comparison,
)
from src.models.inference import load_keras_model
from src.utils.helpers import (
    check_tensorflow_availability,
    ensure_dir,
    get_available_models,
    get_logger,
    load_json,
    resolve_path,
    save_json,
)

logger = get_logger(__name__)


def evaluate_models(config: dict[str, Any]) -> dict[str, Any]:
    """Evaluate every available trained model on the held-out test split."""
    tf_ok, tf_msg = check_tensorflow_availability()
    if not tf_ok:
        raise RuntimeError(tf_msg)

    dataset_cfg = config["dataset"]
    eval_cfg = config["evaluation"]
    results_dir = ensure_dir(eval_cfg["results_dir"])
    class_names = dataset_cfg.get("classes", CANONICAL_CLASSES)
    image_size = tuple(int(x) for x in dataset_cfg["image_size"])
    batch_size = int(config["training"]["batch_size"])

    splits_df = load_splits(dataset_cfg["splits_file"])
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Test split is empty. Run 'python scripts/prepare_dataset.py' first.")

    available = [m for m in get_available_models(config) if m["exists"]]
    if not available:
        raise FileNotFoundError(
            "No trained models found in models/saved/. "
            "Run 'python scripts/train_cnn.py' and/or 'python scripts/train_resnet.py' first."
        )

    y_true = test_df["label_idx"].astype(int).to_numpy()
    evaluated_models: dict[str, dict[str, Any]] = {}
    histories_for_plot: dict[str, dict[str, list[float]]] = {}

    for model_meta in available:
        key = model_meta["key"]
        display_name = model_meta["display_name"]
        model_type = model_meta["model_type"]
        logger.info("Evaluating %s (%s) on %d test images...", display_name, model_meta["path"], len(test_df))

        model = load_keras_model(model_meta["path"])
        test_ds = create_tf_dataset(
            test_df,
            model_type=model_type,
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False,
            augment=False,
        )

        probs = model.predict(test_ds, verbose=0)
        y_pred = np.argmax(probs, axis=1)

        metrics = compute_classification_metrics(y_true=y_true, y_pred=y_pred, class_names=class_names)
        cm_filename = f"confusion_matrix_{key}.png"
        cm_path = results_dir / cm_filename
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            class_names=class_names,
            title=f"Confusion Matrix — {display_name}",
            output_path=cm_path,
        )

        metrics["model_key"] = key
        metrics["display_name"] = display_name
        metrics["model_path"] = str(model_meta["path"])
        metrics["confusion_matrix_plot"] = str(cm_path)
        evaluated_models[display_name] = metrics

        if model_meta["history_exists"]:
            hist_payload = load_json(model_meta["history_path"])
            histories_for_plot[display_name] = hist_payload.get("history", {})

    comparison_plot_path = results_dir / "model_comparison.png"
    plot_model_comparison(evaluated_models, comparison_plot_path)

    training_comp_path = None
    if histories_for_plot:
        training_comp_path = results_dir / "training_comparison.png"
        plot_training_comparison(histories_for_plot, training_comp_path)

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_samples": int(len(test_df)),
        "classes": class_names,
        "averaging_note": (
            "Macro-averaged metrics weight all 6 defect classes equally; "
            "weighted metrics weight each class by its test-split support."
        ),
        "models": evaluated_models,
        "artifacts": {
            "model_comparison_plot": str(comparison_plot_path),
            "training_comparison_plot": str(training_comp_path) if training_comp_path else None,
        },
    }

    summary_path = resolve_path(eval_cfg["summary_file"])
    save_json(summary, summary_path)
    logger.info("Evaluation complete. Summary saved to %s", summary_path)
    return summary
