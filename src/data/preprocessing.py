"""Consistent image preprocessing and augmentation for training, evaluation, and inference."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    import cv2
except ImportError:  # pragma: no cover - OpenCV is in requirements.txt
    cv2 = None


# ImageNet BGR channel means used by Keras ResNet50 (Caffe mode).
RESNET50_IMAGENET_BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def load_image_rgb(image_source: str | Path | bytes | io.BytesIO | Image.Image | np.ndarray) -> np.ndarray:
    """Load an image from path, bytes, PIL Image, or NumPy array and return RGB uint8 (H, W, 3)."""
    if isinstance(image_source, np.ndarray):
        arr = image_source
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected 2D or 3-channel image array, got shape {arr.shape}.")
        return np.clip(arr, 0, 255).astype(np.uint8)

    try:
        if isinstance(image_source, Image.Image):
            pil_img = image_source.convert("RGB")
        elif isinstance(image_source, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(image_source)).convert("RGB")
        elif isinstance(image_source, io.BytesIO):
            image_source.seek(0)
            pil_img = Image.open(image_source).convert("RGB")
        else:
            pil_img = Image.open(Path(image_source)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or unreadable image input: {exc}") from exc

    return np.asarray(pil_img, dtype=np.uint8)


def resize_image(image_rgb: np.ndarray, target_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Resize an RGB image to (height, width) using OpenCV when available, else PIL."""
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if image_rgb.shape[:2] == (target_h, target_w):
        return image_rgb

    if cv2 is not None:
        return cv2.resize(image_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)

    pil_resized = Image.fromarray(image_rgb).resize((target_w, target_h), Image.Resampling.BILINEAR)
    return np.asarray(pil_resized, dtype=np.uint8)


def preprocess_for_model(
    image_rgb: np.ndarray,
    model_type: str = "cnn",
    target_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Preprocess an RGB uint8 image identically across training, evaluation, inference, and Grad-CAM.

    - 'cnn': rescales pixel values to [0.0, 1.0] float32.
    - 'resnet50': converts RGB -> BGR and subtracts ImageNet channel means
      (exact match to tf.keras.applications.resnet50.preprocess_input).
    """
    resized = resize_image(image_rgb, target_size=target_size).astype(np.float32)
    normalized_type = model_type.strip().lower()

    if normalized_type == "cnn":
        return resized / 255.0

    if normalized_type in {"resnet50", "resnet50_finetuned", "resnet"}:
        # Caffe-style preprocessing: RGB -> BGR, then subtract ImageNet mean per channel.
        bgr = resized[..., ::-1]
        return bgr - RESNET50_IMAGENET_BGR_MEAN

    raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'cnn' or 'resnet50'.")


def prepare_batch_array(
    image_source: str | Path | bytes | io.BytesIO | Image.Image | np.ndarray,
    model_type: str = "cnn",
    target_size: tuple[int, int] = (224, 224),
) -> tuple[np.ndarray, np.ndarray]:
    """Load an image and return (original_rgb_uint8, preprocessed_batch_float32)."""
    original_rgb = load_image_rgb(image_source)
    processed = preprocess_for_model(original_rgb, model_type=model_type, target_size=target_size)
    return original_rgb, np.expand_dims(processed, axis=0)


def apply_numpy_augmentation(
    image_rgb: np.ndarray,
    rng: np.random.Generator,
    aug_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply lightweight, label-preserving spatial/contrast augmentations to a uint8 RGB image."""
    cfg = aug_config or {}
    img = image_rgb.copy()

    if cfg.get("horizontal_flip", True) and rng.random() < 0.5:
        img = np.fliplr(img)

    if cfg.get("vertical_flip", True) and rng.random() < 0.5:
        img = np.flipud(img)

    # 90-degree discrete rotations preserve steel strip defect morphology without border artifacts.
    if cfg.get("rotation_factor", 0.0) > 0 and rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        img = np.rot90(img, k=k)

    contrast_factor = float(cfg.get("contrast_factor", 0.0))
    if contrast_factor > 0:
        alpha = float(rng.uniform(1.0 - contrast_factor, 1.0 + contrast_factor))
        mean = img.mean(axis=(0, 1), keepdims=True)
        img = np.clip((img.astype(np.float32) - mean) * alpha + mean, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(img)


def create_tf_dataset(
    df: Any,
    model_type: str,
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    shuffle: bool = False,
    augment: bool = False,
    aug_config: dict[str, Any] | None = None,
    seed: int = 42,
):
    """Build a TensorFlow tf.data.Dataset from a splits DataFrame using shared preprocessing."""
    import tensorflow as tf

    from src.utils.helpers import resolve_path

    filepaths = [str(resolve_path(p)) for p in df["filepath"].tolist()]
    labels = df["label_idx"].astype(np.int32).tolist()
    rng = np.random.default_rng(seed)
    rng_lock = threading.Lock()

    def _load_and_preprocess(path_bytes, label_tensor):
        path_str = path_bytes.numpy().decode("utf-8")
        rgb = load_image_rgb(path_str)
        if augment:
            # Guard PCG64 BitGenerator because tf.data AUTOTUNE invokes py_function across worker threads.
            with rng_lock:
                rgb = apply_numpy_augmentation(rgb, rng=rng, aug_config=aug_config)
        processed = preprocess_for_model(rgb, model_type=model_type, target_size=image_size)
        return processed.astype(np.float32), np.int32(label_tensor.numpy())

    def _tf_mapper(path_tensor, label_tensor):
        img, lbl = tf.py_function(
            func=_load_and_preprocess,
            inp=[path_tensor, label_tensor],
            Tout=[tf.float32, tf.int32],
        )
        img.set_shape((image_size[0], image_size[1], 3))
        lbl.set_shape(())
        return img, lbl

    dataset = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(filepaths), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(_tf_mapper, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset
