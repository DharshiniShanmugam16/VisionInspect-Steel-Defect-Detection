"""Optional Stage-2 fine-tuning for the ResNet50 transfer learning model."""

from __future__ import annotations

from typing import Any

import tensorflow as tf
from tensorflow.keras import callbacks, layers, optimizers

from src.data.dataset_loader import compute_balanced_class_weights, load_splits
from src.data.preprocessing import create_tf_dataset
from src.models.train import plot_training_history
from src.utils.helpers import (
    check_tensorflow_availability,
    ensure_dir,
    get_logger,
    resolve_path,
    save_json,
    set_global_seed,
)

logger = get_logger(__name__)


def fine_tune_resnet50(
    config: dict[str, Any],
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
) -> dict[str, Any]:
    """Unfreeze top ResNet50 layers (excluding BatchNormalization) and fine-tune gently."""
    tf_ok, tf_msg = check_tensorflow_availability()
    if not tf_ok:
        raise RuntimeError(tf_msg)

    dataset_cfg = config["dataset"]
    train_cfg = config["training"]
    ft_cfg = train_cfg["fine_tuning"]
    aug_cfg = config.get("augmentation", {})
    seed = int(train_cfg.get("random_seed", 42))
    set_global_seed(seed)

    base_checkpoint = resolve_path(train_cfg["resnet50"]["model_path"])
    if not base_checkpoint.exists():
        raise FileNotFoundError(
            f"Stage-1 ResNet50 model not found at {base_checkpoint}. "
            "Train stage-1 first with: python scripts/train_resnet.py"
        )

    splits_df = load_splits(dataset_cfg["splits_file"])
    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)

    image_size = tuple(int(x) for x in dataset_cfg["image_size"])
    batch_size = int(batch_size_override or train_cfg["batch_size"])
    epochs = int(epochs_override or ft_cfg["epochs"])
    lr = float(ft_cfg["learning_rate"])
    unfreeze_top_layers = int(ft_cfg.get("unfreeze_top_layers", 30))

    model = tf.keras.models.load_model(base_checkpoint)
    backbone = model.get_layer("resnet50_backbone")
    backbone.trainable = True

    # Freeze lower layers and keep ALL BatchNormalization layers frozen for small-batch stability.
    freeze_until = max(0, len(backbone.layers) - unfreeze_top_layers)
    for idx, layer in enumerate(backbone.layers):
        if idx < freeze_until or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    train_ds = create_tf_dataset(
        train_df,
        model_type="resnet50",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        augment=True,
        aug_config=aug_cfg,
        seed=seed,
    )
    val_ds = create_tf_dataset(
        val_df,
        model_type="resnet50",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        seed=seed,
    )

    class_weights = compute_balanced_class_weights(train_df["label_idx"].values)
    out_model_path = resolve_path(ft_cfg["model_path"])
    out_history_path = resolve_path(ft_cfg["history_path"])
    ensure_dir(out_model_path.parent)
    ensure_dir(out_history_path.parent)

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=str(out_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(ft_cfg.get("early_stopping_patience", 5)),
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=float(ft_cfg.get("reduce_lr_factor", 0.5)),
            patience=int(ft_cfg.get("reduce_lr_patience", 2)),
            min_lr=float(ft_cfg.get("min_lr", 1e-6)),
            verbose=1,
        ),
    ]

    logger.info("Fine-tuning top %d ResNet50 layers at lr=%g...", unfreeze_top_layers, lr)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1,
    )

    serializable_history = {
        key: [float(v) for v in values] for key, values in history.history.items()
    }
    payload = {
        "model_key": "resnet50_finetuned",
        "model_path": str(out_model_path),
        "epochs_completed": len(serializable_history.get("loss", [])),
        "learning_rate": lr,
        "unfreeze_top_layers": unfreeze_top_layers,
        "history": serializable_history,
    }
    save_json(payload, out_history_path)
    plot_path = resolve_path(config["evaluation"]["results_dir"]) / "resnet50_finetuned_training_curves.png"
    plot_training_history(serializable_history, "ResNet50 (Fine-Tuned) — Training History", plot_path)

    if not out_model_path.exists():
        model.save(out_model_path)

    logger.info("Fine-tuning complete. Saved to %s", out_model_path)
    return payload
