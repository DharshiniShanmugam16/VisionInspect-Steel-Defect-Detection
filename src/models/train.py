"""Training pipeline for Custom CNN and ResNet50 transfer learning models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import callbacks

from src.data.dataset_loader import compute_balanced_class_weights, load_splits
from src.data.preprocessing import create_tf_dataset
from src.models.cnn_model import build_custom_cnn
from src.models.resnet_model import build_resnet50_model
from src.utils.helpers import (
    check_tensorflow_availability,
    ensure_dir,
    get_logger,
    resolve_path,
    save_json,
    set_global_seed,
)

logger = get_logger(__name__)


def plot_training_history(
    history_dict: dict[str, list[float]],
    title: str,
    output_path: str | Path,
) -> Path:
    """Save side-by-side loss and accuracy training curves."""
    target = resolve_path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    ax1.plot(epochs, history_dict.get("loss", []), label="Train Loss", color="#2563eb", linewidth=2)
    if "val_loss" in history_dict:
        ax1.plot(epochs, history_dict["val_loss"], label="Val Loss", color="#dc2626", linewidth=2)
    ax1.set_title("Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Sparse Categorical Crossentropy")
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(frameon=False)

    ax2.plot(epochs, history_dict.get("accuracy", []), label="Train Accuracy", color="#2563eb", linewidth=2)
    if "val_accuracy" in history_dict:
        ax2.plot(epochs, history_dict["val_accuracy"], label="Val Accuracy", color="#16a34a", linewidth=2)
    ax2.set_title("Accuracy Curve")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(frameon=False)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return target


def train_model(
    model_choice: str,
    config: dict[str, Any],
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    weights: str | None = "imagenet",
    weights_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train either 'cnn' or 'resnet50' using the splits manifest and config.yaml."""
    tf_ok, tf_msg = check_tensorflow_availability()
    if not tf_ok:
        raise RuntimeError(tf_msg)

    dataset_cfg = config["dataset"]
    train_cfg = config["training"]
    aug_cfg = config.get("augmentation", {})
    seed = int(train_cfg.get("random_seed", 42))
    set_global_seed(seed)

    splits_df = load_splits(dataset_cfg["splits_file"])
    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError("Train or validation split is empty. Re-run scripts/prepare_dataset.py.")

    image_size = tuple(int(x) for x in dataset_cfg["image_size"])
    num_classes = int(dataset_cfg["num_classes"])
    batch_size = int(batch_size_override or train_cfg["batch_size"])

    choice = model_choice.strip().lower()
    if choice not in {"cnn", "resnet50"}:
        raise ValueError(f"Unsupported model_choice '{model_choice}'. Choose 'cnn' or 'resnet50'.")

    model_params = train_cfg[choice]
    epochs = int(epochs_override or model_params["epochs"])
    learning_rate = float(model_params["learning_rate"])
    dropout_rate = float(model_params.get("dropout_rate", 0.4))
    model_path = resolve_path(model_params["model_path"])
    history_path = resolve_path(model_params["history_path"])
    ensure_dir(model_path.parent)
    ensure_dir(history_path.parent)

    logger.info("Preparing tf.data pipelines for %s (train=%d, val=%d)...", choice, len(train_df), len(val_df))
    train_ds = create_tf_dataset(
        train_df,
        model_type=choice,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        augment=True,
        aug_config=aug_cfg,
        seed=seed,
    )
    val_ds = create_tf_dataset(
        val_df,
        model_type=choice,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        seed=seed,
    )

    class_weights = compute_balanced_class_weights(train_df["label_idx"].values)
    logger.info("Computed class weights: %s", class_weights)

    input_shape = (image_size[0], image_size[1], 3)
    if choice == "cnn":
        model = build_custom_cnn(
            input_shape=input_shape,
            num_classes=num_classes,
            learning_rate=learning_rate,
            dropout_rate=dropout_rate,
        )
        plot_title = "Custom CNN — Training & Validation History"
        plot_path = resolve_path(config["evaluation"]["results_dir"]) / "cnn_training_curves.png"
    else:
        model = build_resnet50_model(
            input_shape=input_shape,
            num_classes=num_classes,
            learning_rate=learning_rate,
            dropout_rate=dropout_rate,
            weights=weights,
            weights_path=weights_path,
        )
        plot_title = "ResNet50 (Transfer Learning) — Training & Validation History"
        plot_path = resolve_path(config["evaluation"]["results_dir"]) / "resnet50_training_curves.png"

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=int(model_params.get("early_stopping_patience", 8)),
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=float(model_params.get("reduce_lr_factor", 0.5)),
            patience=int(model_params.get("reduce_lr_patience", 3)),
            min_lr=float(model_params.get("min_lr", 1e-5)),
            verbose=1,
        ),
    ]

    logger.info("Starting training for %s (%d max epochs, batch_size=%d)...", choice, epochs, batch_size)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1,
    )

    # Persist serializable float lists and metadata
    serializable_history = {
        key: [float(v) for v in values] for key, values in history.history.items()
    }
    history_payload = {
        "model_key": choice,
        "model_path": str(model_path),
        "epochs_completed": len(serializable_history.get("loss", [])),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "random_seed": seed,
        "history": serializable_history,
    }
    save_json(history_payload, history_path)
    plot_training_history(serializable_history, plot_title, plot_path)

    # Ensure best checkpoint exists even if validation loss did not improve after epoch 1
    if not model_path.exists():
        model.save(model_path)

    logger.info("Training complete. Model saved to %s", model_path)
    return history_payload
