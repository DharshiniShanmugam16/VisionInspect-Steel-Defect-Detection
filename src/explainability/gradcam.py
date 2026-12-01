"""Grad-CAM explainability for Custom CNN and ResNet50 defect classification models.

Limitations of Grad-CAM:
    Grad-CAM highlights spatial regions whose convolutional feature activations had positive
    gradient influence on the predicted class score. It is a qualitative visual aid, NOT a
    pixel-accurate segmentation mask and NOT proof that a model's classification is correct.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - OpenCV is in requirements.txt
    cv2 = None

from PIL import Image


def find_target_conv_layer(model: Any, preferred_layer: str | None = None) -> tuple[str, bool]:
    """Identify an appropriate 4D convolutional layer name and whether it lives inside a nested backbone.

    Returns (layer_name, is_nested_resnet_backbone).
    """
    # Check for nested ResNet50 backbone first (standard in VisionInspect_ResNet50)
    layer_names = [layer.name for layer in model.layers]
    if "resnet50_backbone" in layer_names:
        backbone = model.get_layer("resnet50_backbone")
        if preferred_layer and any(l.name == preferred_layer for l in backbone.layers):
            return preferred_layer, True
        return "conv5_block3_out", True

    if preferred_layer and preferred_layer in layer_names:
        return preferred_layer, False

    # Fallback: find the last 4D feature-map layer (typically a Conv2D or ReLU after Conv2D)
    for layer in reversed(model.layers):
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None and hasattr(layer, "output"):
            output_shape = tuple(layer.output.shape)
        if output_shape and len(output_shape) == 4 and "pool" not in layer.name.lower():
            return layer.name, False

    raise ValueError("Could not locate a suitable 4D convolutional layer for Grad-CAM.")


def normalize_and_pool_gradients(
    conv_outputs: np.ndarray,
    gradients: np.ndarray,
) -> np.ndarray:
    """Compute a normalized [0, 1] 2D Grad-CAM heatmap from feature maps and gradients.

    Separated as a pure NumPy helper so the math can be verified independently in unit tests.
    """
    conv_arr = np.asarray(conv_outputs, dtype=np.float32)
    grad_arr = np.asarray(gradients, dtype=np.float32)

    if conv_arr.ndim == 4:
        conv_arr = conv_arr[0]
    if grad_arr.ndim == 4:
        grad_arr = grad_arr[0]

    if conv_arr.shape != grad_arr.shape or conv_arr.ndim != 3:
        raise ValueError(
            f"Expected matching 3D (H, W, C) feature map and gradient shapes, "
            f"got {conv_arr.shape} and {grad_arr.shape}."
        )

    # Global average pooling of gradients over height and width -> channel importance weights
    weights = np.mean(grad_arr, axis=(0, 1))
    cam = np.tensordot(conv_arr, weights, axes=([2], [0]))

    # ReLU keeps only features with positive influence on the target class
    cam = np.maximum(cam, 0.0)
    max_val = float(np.max(cam))
    if max_val > 1e-8:
        cam = cam / max_val
    else:
        cam = np.zeros_like(cam, dtype=np.float32)
    return cam.astype(np.float32)


def compute_gradcam_heatmap(
    model: Any,
    preprocessed_batch: np.ndarray,
    class_index: int | None = None,
    target_layer_name: str | None = None,
) -> tuple[np.ndarray, str]:
    """Compute a 2D [0, 1] Grad-CAM heatmap for the given preprocessed batch (1, H, W, 3).

    Supports both flat Keras models (Custom CNN) and nested ResNet50 transfer models.
    """
    import tensorflow as tf

    resolved_layer, is_nested_backbone = find_target_conv_layer(model, target_layer_name)
    input_tensor = tf.convert_to_tensor(preprocessed_batch, dtype=tf.float32)

    if is_nested_backbone:
        backbone = model.get_layer("resnet50_backbone")
        backbone_idx = [l.name for l in model.layers].index("resnet50_backbone")
        head_layers = model.layers[backbone_idx + 1 :]

        with tf.GradientTape() as tape:
            if resolved_layer == backbone.layers[-1].name or resolved_layer == "conv5_block3_out":
                conv_outputs = backbone(input_tensor, training=False)
                tape.watch(conv_outputs)
                x = conv_outputs
            else:
                # Build sub-extractor only when targeting an internal backbone layer
                sub_model = tf.keras.Model(
                    inputs=backbone.inputs,
                    outputs=[backbone.get_layer(resolved_layer).output, backbone.output],
                )
                conv_outputs, x = sub_model(input_tensor, training=False)
                tape.watch(conv_outputs)

            for layer in head_layers:
                x = layer(x, training=False)

            if class_index is None:
                class_index = int(tf.argmax(x[0]))
            target_score = x[:, class_index]

        grads = tape.gradient(target_score, conv_outputs)
    else:
        target_layer = model.get_layer(resolved_layer)
        model_inputs = (
            model.inputs[0]
            if isinstance(model.inputs, list) and len(model.inputs) == 1
            else model.inputs
        )
        grad_model = tf.keras.Model(
            inputs=model_inputs,
            outputs=[target_layer.output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(input_tensor, training=False)
            tape.watch(conv_outputs)
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))
            target_score = predictions[:, class_index]

        grads = tape.gradient(target_score, conv_outputs)

    if grads is None:
        raise RuntimeError(
            f"Grad-CAM gradients were None for layer '{resolved_layer}'. "
            "Verify the layer connects directly to the model output."
        )

    heatmap = normalize_and_pool_gradients(conv_outputs.numpy(), grads.numpy())
    return heatmap, resolved_layer


def overlay_gradcam_heatmap(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize heatmap to original image dimensions and produce (colored_heatmap_rgb, overlay_rgb)."""
    orig_h, orig_w = original_rgb.shape[:2]
    hm_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)

    if cv2 is not None:
        resized_hm = cv2.resize(hm_uint8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        colored_bgr = cv2.applyColorMap(resized_hm, cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
        blended = cv2.addWeighted(
            original_rgb.astype(np.uint8),
            1.0 - alpha,
            colored_rgb.astype(np.uint8),
            alpha,
            0,
        )
        return colored_rgb, blended

    # Fallback without OpenCV
    import matplotlib

    matplotlib.use("Agg")
    hm_resized = np.asarray(
        Image.fromarray(hm_uint8).resize((orig_w, orig_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    rgba = matplotlib.colormaps["jet"](hm_resized)
    colored_rgb = np.uint8(rgba[:, :, :3] * 255.0)
    blended = np.uint8(
        np.clip(original_rgb.astype(np.float32) * (1.0 - alpha) + colored_rgb.astype(np.float32) * alpha, 0, 255)
    )
    return colored_rgb, blended
