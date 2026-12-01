"""Transfer learning model (Model B) using ResNet50 with ImageNet weights."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow.keras import Model, layers, optimizers
from tensorflow.keras.applications import ResNet50


def build_resnet50_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 6,
    learning_rate: float = 0.0005,
    dropout_rate: float = 0.4,
    weights: str | None = "imagenet",
    weights_path: str | Path | None = None,
) -> Model:
    """Build and compile a frozen ResNet50 backbone with a custom 6-class head.

    Inputs are expected to be preprocessed with ResNet50 Caffe preprocessing
    (implemented in src/data/preprocessing.py).
    """
    resolved_weights: str | None = str(weights_path) if weights_path else weights

    try:
        base_model = ResNet50(
            include_top=False,
            weights=resolved_weights,
            input_shape=input_shape,
            name="resnet50_backbone",
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to load ResNet50 pretrained weights. If running in an offline or "
            "network-restricted environment, download "
            "'resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5' manually from the Keras "
            "applications release cache, place it in ~/.keras/models/ (or pass --weights-path), "
            f"and retry. Underlying error: {exc}"
        ) from exc

    # Freeze pretrained weights for initial feature-extraction stage.
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape, name="input_image")
    # Pass training=False so BatchNormalization layers keep ImageNet running statistics.
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.Dropout(dropout_rate * 0.75, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="VisionInspect_ResNet50")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
