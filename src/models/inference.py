"""Inference interface for predicting surface defect classes from single images."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.preprocessing import prepare_batch_array
from src.utils.helpers import CANONICAL_CLASSES, check_tensorflow_availability, resolve_path


def load_keras_model(model_path: str | Path) -> Any:
    """Load a saved Keras model from disk with clear diagnostics if TensorFlow is missing."""
    tf_ok, tf_msg = check_tensorflow_availability()
    if not tf_ok:
        raise RuntimeError(tf_msg)

    import tensorflow as tf

    resolved = resolve_path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Trained model file not found: {resolved}. Train the model before running inference."
        )
    return tf.keras.models.load_model(resolved)


class DefectPredictor:
    """Encapsulates preprocessing, forward pass, and structured prediction output."""

    def __init__(
        self,
        model: Any,
        model_name: str,
        model_type: str,
        class_names: list[str] | None = None,
        image_size: tuple[int, int] = (224, 224),
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.model_type = model_type
        self.class_names = class_names or CANONICAL_CLASSES
        self.image_size = image_size

    @classmethod
    def from_file(
        cls,
        model_path: str | Path,
        model_name: str,
        model_type: str,
        class_names: list[str] | None = None,
        image_size: tuple[int, int] = (224, 224),
    ) -> "DefectPredictor":
        """Create a DefectPredictor by loading a saved Keras model file."""
        model = load_keras_model(model_path)
        return cls(
            model=model,
            model_name=model_name,
            model_type=model_type,
            class_names=class_names,
            image_size=image_size,
        )

    def predict(
        self,
        image_source: str | Path | bytes | io.BytesIO | Image.Image | np.ndarray,
    ) -> dict[str, Any]:
        """Run single-image preprocessing and prediction, returning probabilities and metadata."""
        original_rgb, batch_input = prepare_batch_array(
            image_source=image_source,
            model_type=self.model_type,
            target_size=self.image_size,
        )

        start = time.perf_counter()
        raw_output = self.model.predict(batch_input, verbose=0)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        probs = np.asarray(raw_output, dtype=np.float64).reshape(-1)
        if probs.shape[0] != len(self.class_names):
            raise ValueError(
                f"Model output size ({probs.shape[0]}) does not match class count ({len(self.class_names)})."
            )

        # Normalize defensively if a model outputs unnormalized logits or slight floating-point drift.
        prob_sum = float(np.sum(probs))
        if not np.isclose(prob_sum, 1.0, atol=1e-3) or np.any(probs < 0):
            shifted = probs - np.max(probs)
            exp_vals = np.exp(shifted)
            probs = exp_vals / np.sum(exp_vals)
        else:
            probs = probs / prob_sum

        pred_idx = int(np.argmax(probs))
        pred_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])
        prob_dict = {name: float(probs[i]) for i, name in enumerate(self.class_names)}

        return {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "predicted_index": pred_idx,
            "predicted_class": pred_class,
            "confidence": confidence,
            "probabilities": prob_dict,
            "inference_time_ms": elapsed_ms,
            "image_height": int(original_rgb.shape[0]),
            "image_width": int(original_rgb.shape[1]),
            "original_rgb": original_rgb,
            "preprocessed_batch": batch_input,
        }
