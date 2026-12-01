"""Unit tests for inference, metrics computation, Grad-CAM math, and report exports."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.dataset_loader import CANONICAL_CLASSES
from src.evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
)
from src.explainability.gradcam import normalize_and_pool_gradients, overlay_gradcam_heatmap
from src.models.inference import DefectPredictor
from src.utils.reporting import (
    create_report_payload,
    generate_report_csv_bytes,
    generate_report_json_bytes,
    generate_report_pdf_bytes,
    save_report_files,
)


class _MockClassifier:
    """Minimal mock model matching Keras .predict(batch) signature."""

    def __init__(self, probs: list[float]) -> None:
        self._probs = np.array([probs], dtype=np.float32)

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert batch.ndim == 4
        return self._probs


class TestInferenceMetricsAndReporting(unittest.TestCase):
    def test_defect_predictor_with_mock_model(self) -> None:
        mock_probs = [0.05, 0.10, 0.65, 0.08, 0.07, 0.05]
        predictor = DefectPredictor(
            model=_MockClassifier(mock_probs),
            model_name="Mock CNN",
            model_type="cnn",
            class_names=CANONICAL_CLASSES,
            image_size=(224, 224),
        )
        img = np.random.randint(0, 255, size=(120, 140, 3), dtype=np.uint8)
        result = predictor.predict(img)

        self.assertEqual(result["predicted_class"], "Patches")
        self.assertAlmostEqual(result["confidence"], 0.65, places=4)
        self.assertEqual(result["preprocessed_batch"].shape, (1, 224, 224, 3))
        self.assertEqual(result["image_height"], 120)
        self.assertEqual(result["image_width"], 140)
        self.assertEqual(len(result["probabilities"]), 6)

    def test_defect_predictor_rejects_mismatched_output_shape(self) -> None:
        predictor = DefectPredictor(
            model=_MockClassifier([0.5, 0.5]),
            model_name="Broken Mock",
            model_type="cnn",
            class_names=CANONICAL_CLASSES,
        )
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            predictor.predict(img)

    def test_gradcam_pooling_and_overlay(self) -> None:
        conv_out = np.zeros((1, 4, 4, 2), dtype=np.float32)
        conv_out[0, 2:, 2:, 0] = 5.0
        grads = np.zeros((1, 4, 4, 2), dtype=np.float32)
        grads[0, :, :, 0] = 2.0

        heatmap = normalize_and_pool_gradients(conv_out, grads)
        self.assertEqual(heatmap.shape, (4, 4))
        self.assertAlmostEqual(float(heatmap.max()), 1.0, places=5)
        self.assertAlmostEqual(float(heatmap[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(heatmap[3, 3]), 1.0, places=5)

        original = np.full((100, 120, 3), 128, dtype=np.uint8)
        colored, overlay = overlay_gradcam_heatmap(original, heatmap, alpha=0.45)
        self.assertEqual(colored.shape, (100, 120, 3))
        self.assertEqual(overlay.shape, (100, 120, 3))
        self.assertEqual(overlay.dtype, np.uint8)

    def test_classification_metrics_plots_and_report_exports(self) -> None:
        y_true = [0, 1, 2, 3, 4, 5, 0, 1]
        y_pred = [0, 1, 2, 3, 4, 4, 0, 1]
        metrics = compute_classification_metrics(y_true, y_pred, CANONICAL_CLASSES)
        self.assertEqual(metrics["num_samples"], 8)
        self.assertAlmostEqual(metrics["accuracy"], 0.875, places=4)
        self.assertEqual(len(metrics["confusion_matrix"]), 6)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            cm_path = plot_confusion_matrix(
                metrics["confusion_matrix"],
                CANONICAL_CLASSES,
                "Test Confusion Matrix",
                tmp_path / "cm.png",
            )
            comp_path = plot_model_comparison(
                {"Mock CNN": metrics},
                tmp_path / "comp.png",
            )
            self.assertTrue(cm_path.exists())
            self.assertTrue(comp_path.exists())

            probs = {c: 1.0 / 6.0 for c in CANONICAL_CLASSES}
            probs["Scratches"] = 0.70
            report = create_report_payload(
                filename="sample.png",
                model_name="Custom CNN (From Scratch)",
                predicted_class="Scratches",
                confidence=0.70,
                probabilities=probs,
                image_width=200,
                image_height=200,
                gradcam_layer="last_conv",
            )
            json_bytes = generate_report_json_bytes(report)
            parsed = json.loads(json_bytes.decode("utf-8"))
            self.assertEqual(parsed["predicted_defect_category"], "Scratches")

            csv_bytes = generate_report_csv_bytes(report)
            self.assertIn(b"VisionInspect", csv_bytes)

            original = np.full((100, 100, 3), 180, dtype=np.uint8)
            pdf_bytes = generate_report_pdf_bytes(
                report, original_rgb=original, gradcam_overlay_rgb=original
            )
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))

            saved = save_report_files(
                report=report,
                output_dir=tmp_path / "reports",
                stem="test_report",
                original_rgb=original,
                gradcam_overlay_rgb=original,
            )
            self.assertTrue(saved["pdf"].exists())
            self.assertTrue(saved["csv"].exists())
            self.assertTrue(saved["json"].exists())


if __name__ == "__main__":
    unittest.main()
