"""Unit tests for label mapping, preprocessing, deduplication, splitting, and analysis."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.dataset_analysis import analyze_dataset
from src.data.dataset_loader import (
    CANONICAL_CLASSES,
    create_stratified_splits,
    discover_dataset,
    get_class_mappings,
    infer_class_from_filename,
    normalize_class_name,
    save_splits,
)
from src.data.preprocessing import (
    RESNET50_IMAGENET_BGR_MEAN,
    load_image_rgb,
    preprocess_for_model,
)


class TestPreprocessingAndDataset(unittest.TestCase):
    def test_canonical_class_mapping_and_normalization(self) -> None:
        class_to_idx, idx_to_class = get_class_mappings()
        self.assertEqual(len(class_to_idx), 6)
        self.assertEqual(idx_to_class[0], "Crazing")

        self.assertEqual(normalize_class_name("rolled-in_scale"), "Rolled-in Scale")
        self.assertEqual(normalize_class_name("pitted_surface"), "Pitted Surface")
        self.assertEqual(normalize_class_name("PS"), "Pitted Surface")
        self.assertIsNone(normalize_class_name("unknown_label"))

        self.assertEqual(infer_class_from_filename("Cr_12.bmp"), "Crazing")
        self.assertEqual(infer_class_from_filename("RS_004.jpg"), "Rolled-in Scale")
        self.assertIsNone(infer_class_from_filename("random_img.png"))

    def test_load_image_rgb_and_invalid_input(self) -> None:
        gray = np.full((64, 80), 120, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(gray, mode="L").save(buf, format="PNG")

        loaded = load_image_rgb(buf.getvalue())
        self.assertEqual(loaded.shape, (64, 80, 3))
        self.assertEqual(loaded.dtype, np.uint8)
        self.assertTrue(np.all(loaded == 120))

        with self.assertRaises(ValueError):
            load_image_rgb(b"not-an-image")

    def test_preprocessing_cnn_vs_resnet50(self) -> None:
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255  # R
        rgb[:, :, 1] = 128  # G
        rgb[:, :, 2] = 0    # B

        cnn_out = preprocess_for_model(rgb, model_type="cnn", target_size=(224, 224))
        self.assertEqual(cnn_out.shape, (224, 224, 3))
        self.assertEqual(cnn_out.dtype, np.float32)
        self.assertAlmostEqual(float(cnn_out[0, 0, 0]), 1.0, places=4)
        self.assertAlmostEqual(float(cnn_out[0, 0, 2]), 0.0, places=4)

        resnet_out = preprocess_for_model(rgb, model_type="resnet50", target_size=(224, 224))
        self.assertEqual(resnet_out.shape, (224, 224, 3))
        self.assertEqual(resnet_out.dtype, np.float32)
        self.assertAlmostEqual(float(resnet_out[0, 0, 0]), -float(RESNET50_IMAGENET_BGR_MEAN[0]), places=2)
        self.assertAlmostEqual(float(resnet_out[0, 0, 2]), 255.0 - float(RESNET50_IMAGENET_BGR_MEAN[2]), places=2)

    def test_discover_split_and_analyze_deduplicates_exact_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            dataset_dir = tmp_path / "dataset"
            out_dir = tmp_path / "results"

            # Create 10 synthetic unique images per class + 1 exact duplicate per class
            for cls_idx, cls_name in enumerate(CANONICAL_CLASSES):
                cls_dir = dataset_dir / cls_name.lower().replace(" ", "_")
                cls_dir.mkdir(parents=True, exist_ok=True)
                for sample_idx in range(10):
                    arr = np.full((32, 32, 3), (cls_idx * 30 + sample_idx) % 255, dtype=np.uint8)
                    Image.fromarray(arr).save(cls_dir / f"img_{sample_idx}.png")
                dup_src = (cls_dir / "img_0.png").read_bytes()
                (cls_dir / "img_0_dup.png").write_bytes(dup_src)

            discovery = discover_dataset(dataset_dir)
            self.assertTrue(discovery["exists"])
            self.assertEqual(len(discovery["records"]), 66)

            splits_df, summary = create_stratified_splits(
                discovery["records"],
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                random_seed=42,
                deduplicate_exact=True,
            )
            self.assertEqual(summary["exact_duplicates_removed"], 6)
            self.assertEqual(summary["final_unique_images"], 60)
            self.assertEqual(set(splits_df["split"].unique()), {"train", "val", "test"})
            self.assertEqual(splits_df["sha256"].nunique(), 60)

            splits_csv = save_splits(splits_df, tmp_path / "splits.csv")
            analysis = analyze_dataset(dataset_dir=dataset_dir, splits_path=splits_csv, output_dir=out_dir)
            self.assertTrue(analysis["installed"])
            self.assertEqual(analysis["total_images"], 66)
            self.assertEqual(analysis["unique_images"], 60)
            self.assertTrue((out_dir / "dataset_class_distribution.png").exists())
            self.assertTrue((out_dir / "dataset_samples.png").exists())


if __name__ == "__main__":
    unittest.main()
