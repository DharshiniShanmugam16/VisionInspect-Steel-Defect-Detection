"""Unit tests for Grad-CAM layer resolution, gradient pooling, overlay, and Keras pipeline."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from src.explainability.gradcam import (
    compute_gradcam_heatmap,
    find_target_conv_layer,
    normalize_and_pool_gradients,
    overlay_gradcam_heatmap,
)
from src.utils.helpers import check_tensorflow_availability

TF_AVAILABLE, TF_REASON = check_tensorflow_availability()


def _has_colormap_backend() -> bool:
    """Return True if either OpenCV or Matplotlib can be imported in this runtime."""
    try:
        import cv2  # noqa: F401

        return True
    except Exception:
        pass
    try:
        import matplotlib  # noqa: F401

        return True
    except Exception:
        return False


COLORMAP_AVAILABLE = _has_colormap_backend()


class _FakeLayer:
    """Minimal layer stub for testing find_target_conv_layer without TensorFlow."""

    def __init__(self, name: str, output_shape: tuple[int | None, ...], layers: list | None = None) -> None:
        self.name = name
        self.output_shape = output_shape
        self.layers = layers or []


class _FakeModel:
    """Minimal model stub exposing .layers and .get_layer()."""

    def __init__(self, layers: list[_FakeLayer]) -> None:
        self.layers = layers

    def get_layer(self, name: str) -> _FakeLayer:
        for layer in self.layers:
            if layer.name == name:
                return layer
        raise ValueError(f"Layer '{name}' not found")


class TestGradCAM(unittest.TestCase):
    def test_find_target_conv_layer_for_flat_and_nested_models(self) -> None:
        flat_model = _FakeModel(
            [
                _FakeLayer("input_image", (None, 224, 224, 3)),
                _FakeLayer("conv_block1", (None, 112, 112, 32)),
                _FakeLayer("last_conv", (None, 28, 28, 256)),
                _FakeLayer("pool_block4", (None, 14, 14, 256)),
                _FakeLayer("predictions", (None, 6)),
            ]
        )
        layer_name, is_nested = find_target_conv_layer(flat_model, preferred_layer="last_conv")
        self.assertEqual(layer_name, "last_conv")
        self.assertFalse(is_nested)

        # Fallback to last non-pooling 4D layer when preferred layer is omitted
        fallback_name, is_nested_fb = find_target_conv_layer(flat_model, preferred_layer=None)
        self.assertEqual(fallback_name, "last_conv")
        self.assertFalse(is_nested_fb)

        # Nested ResNet50 backbone detection
        nested_backbone = _FakeLayer(
            "resnet50_backbone",
            (None, 7, 7, 2048),
            layers=[
                _FakeLayer("conv4_block6_out", (None, 14, 14, 1024)),
                _FakeLayer("conv5_block3_out", (None, 7, 7, 2048)),
            ],
        )
        nested_model = _FakeModel(
            [
                _FakeLayer("input_image", (None, 224, 224, 3)),
                nested_backbone,
                _FakeLayer("predictions", (None, 6)),
            ]
        )
        res_layer, res_nested = find_target_conv_layer(nested_model, preferred_layer="conv5_block3_out")
        self.assertEqual(res_layer, "conv5_block3_out")
        self.assertTrue(res_nested)

    def test_find_target_conv_layer_raises_when_no_4d_layer_exists(self) -> None:
        mlp_model = _FakeModel(
            [
                _FakeLayer("dense_1", (None, 128)),
                _FakeLayer("predictions", (None, 6)),
            ]
        )
        with self.assertRaises(ValueError):
            find_target_conv_layer(mlp_model)

    def test_normalize_and_pool_gradients_relu_and_zero_handling(self) -> None:
        conv_out = np.zeros((1, 4, 4, 2), dtype=np.float32)
        conv_out[0, 0:2, 0:2, 0] = -4.0  # negative contribution after positive weight
        conv_out[0, 2:4, 2:4, 0] = 6.0   # strong positive activation

        grads = np.zeros((1, 4, 4, 2), dtype=np.float32)
        grads[0, :, :, 0] = 2.0

        heatmap = normalize_and_pool_gradients(conv_out, grads)
        self.assertEqual(heatmap.shape, (4, 4))
        self.assertEqual(heatmap.dtype, np.float32)
        self.assertAlmostEqual(float(heatmap[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(heatmap[3, 3]), 1.0, places=5)

        # Zero gradients should safely return an all-zero heatmap rather than NaNs
        zero_heatmap = normalize_and_pool_gradients(conv_out, np.zeros_like(grads))
        self.assertTrue(np.all(zero_heatmap == 0.0))

        # Shape mismatch must raise ValueError
        with self.assertRaises(ValueError):
            normalize_and_pool_gradients(conv_out, np.zeros((1, 2, 2, 2), dtype=np.float32))

    @unittest.skipUnless(COLORMAP_AVAILABLE, "Requires OpenCV or Matplotlib for colormap rendering")
    def test_overlay_gradcam_heatmap_resizes_to_original_shape(self) -> None:
        original = np.full((90, 150, 3), 140, dtype=np.uint8)
        heatmap = np.linspace(0.0, 1.0, 49, dtype=np.float32).reshape(7, 7)

        colored_rgb, overlay_rgb = overlay_gradcam_heatmap(original, heatmap, alpha=0.45)
        self.assertEqual(colored_rgb.shape, (90, 150, 3))
        self.assertEqual(overlay_rgb.shape, (90, 150, 3))
        self.assertEqual(overlay_rgb.dtype, np.uint8)

    @unittest.skipUnless(TF_AVAILABLE, f"TensorFlow unavailable in current runtime: {TF_REASON}")
    def test_compute_gradcam_heatmap_with_custom_cnn(self) -> None:
        from src.models.cnn_model import build_custom_cnn

        model = build_custom_cnn(input_shape=(64, 64, 3), num_classes=6)
        batch = np.random.default_rng(42).random((1, 64, 64, 3), dtype=np.float32)

        heatmap, resolved_layer = compute_gradcam_heatmap(
            model=model,
            preprocessed_batch=batch,
            class_index=0,
            target_layer_name="last_conv",
        )
        self.assertEqual(resolved_layer, "last_conv")
        self.assertEqual(heatmap.ndim, 2)
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
