"""Unit tests for SQLite initialization, inspection logging, filtering, and CSV export."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.database.db import init_db
from src.database.history import (
    delete_inspection,
    export_history_csv,
    get_inspection_by_id,
    list_inspections,
    record_inspection,
)


class TestDatabaseHistory(unittest.TestCase):
    def test_database_lifecycle_and_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_file = Path(tmp_dir) / "test_visioninspect.db"
            init_db(db_file)
            self.assertTrue(db_file.exists())

            probs_1 = {
                "Crazing": 0.02,
                "Inclusion": 0.03,
                "Patches": 0.05,
                "Pitted Surface": 0.04,
                "Rolled-in Scale": 0.01,
                "Scratches": 0.85,
            }
            probs_2 = {
                "Crazing": 0.78,
                "Inclusion": 0.08,
                "Patches": 0.04,
                "Pitted Surface": 0.04,
                "Rolled-in Scale": 0.03,
                "Scratches": 0.03,
            }

            id1 = record_inspection(
                db_path=db_file,
                filename="strip_001.png",
                model_name="Custom CNN (From Scratch)",
                predicted_class="Scratches",
                confidence=0.85,
                probabilities=probs_1,
                summary_text="High-confidence detection of Scratches.",
                image_width=200,
                image_height=200,
                gradcam_generated=True,
                gradcam_layer="last_conv",
            )
            id2 = record_inspection(
                db_path=db_file,
                filename="strip_002.png",
                model_name="ResNet50 (Transfer Learning)",
                predicted_class="Crazing",
                confidence=0.78,
                probabilities=probs_2,
                summary_text="Moderate-confidence detection of Crazing.",
                image_width=200,
                image_height=200,
                gradcam_generated=True,
                gradcam_layer="conv5_block3_out",
            )

            all_rows = list_inspections(db_file)
            self.assertEqual(len(all_rows), 2)
            self.assertEqual(all_rows[0]["id"], id2)

            filtered_class = list_inspections(db_file, defect_filter="Scratches")
            self.assertEqual(len(filtered_class), 1)
            self.assertEqual(filtered_class[0]["filename"], "strip_001.png")

            filtered_search = list_inspections(db_file, search_query="strip_002")
            self.assertEqual(len(filtered_search), 1)
            self.assertEqual(filtered_search[0]["id"], id2)

            detail = get_inspection_by_id(db_file, id1)
            self.assertIsNotNone(detail)
            self.assertEqual(detail["probabilities"]["Scratches"], 0.85)
            self.assertTrue(detail["gradcam_generated"])

            csv_text = export_history_csv(db_file)
            self.assertIn("strip_001.png", csv_text)
            self.assertIn("strip_002.png", csv_text)

            self.assertTrue(delete_inspection(db_file, id1))
            self.assertIsNone(get_inspection_by_id(db_file, id1))
            self.assertEqual(len(list_inspections(db_file)), 1)


if __name__ == "__main__":
    unittest.main()
