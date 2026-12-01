"""Custom Convolutional Neural Network (Model A) built from scratch with TensorFlow/Keras."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, layers, optimizers


def build_custom_cnn(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 6,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.4,
) -> Model:
    """Build and compile a modular 4-block CNN for steel surface defect classification.

    Note: Pixel rescaling to [0, 1] is performed in src/data/preprocessing.py so that
    training, evaluation, inference, and Grad-CAM share an identical input contract.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Normalize low-contrast steel textures per channel and adapt quickly on small epoch counts.
    x = layers.BatchNormalization(momentum=0.9, name="input_bn")(inputs)

    # Block 1: Low-level edge and scratch features
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv_block1")(x)
    x = layers.BatchNormalization(momentum=0.9, name="bn_block1")(x)
    x = layers.ReLU(name="relu_block1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block1")(x)

    # Block 2: Local texture patterns (pitting, crazing lines)
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv_block2")(x)
    x = layers.BatchNormalization(momentum=0.9, name="bn_block2")(x)
    x = layers.ReLU(name="relu_block2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block2")(x)

    # Block 3: Mid-level defect structures
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv_block3")(x)
    x = layers.BatchNormalization(momentum=0.9, name="bn_block3")(x)
    x = layers.ReLU(name="relu_block3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block3")(x)

    # Block 4: High-level semantic defect features (targeted by Grad-CAM)
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="last_conv")(x)
    x = layers.BatchNormalization(momentum=0.9, name="last_conv_bn")(x)
    x = layers.ReLU(name="last_conv_relu")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block4")(x)

    # Classification head using Global Average Pooling to limit parameter count
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="VisionInspect_CustomCNN")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
