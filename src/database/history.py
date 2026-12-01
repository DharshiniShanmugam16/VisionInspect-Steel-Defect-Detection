"""Inspection history CRUD operations, filtering, and CSV export."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.database.db import db_session, init_db


def record_inspection(
    db_path: str | Path,
    filename: str,
    model_name: str,
    predicted_class: str,
    confidence: float,
    probabilities: dict[str, float],
    summary_text: str,
    image_width: int | None = None,
    image_height: int | None = None,
    gradcam_generated: bool = False,
    gradcam_layer: str | None = None,
    saved_image_path: str | None = None,
    timestamp: str | None = None,
) -> int:
    """Insert a new inspection record into SQLite and return its generated row ID."""
    init_db(db_path)
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    probs_json = json.dumps(probabilities)

    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO inspections (
                timestamp, filename, image_width, image_height,
                model_name, predicted_class, confidence, probabilities_json,
                summary_text, gradcam_generated, gradcam_layer, saved_image_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                filename,
                image_width,
                image_height,
                model_name,
                predicted_class,
                float(confidence),
                probs_json,
                summary_text,
                1 if gradcam_generated else 0,
                gradcam_layer,
                saved_image_path,
            ),
        )
        return int(cursor.lastrowid)


def _row_to_dict(row: Any) -> dict[str, Any]:
    """Convert a sqlite3.Row into a standard dictionary with parsed probabilities."""
    item = dict(row)
    try:
        item["probabilities"] = json.loads(item.get("probabilities_json", "{}"))
    except json.JSONDecodeError:
        item["probabilities"] = {}
    item["gradcam_generated"] = bool(item.get("gradcam_generated", 0))
    return item


def list_inspections(
    db_path: str | Path,
    search_query: str = "",
    defect_filter: str = "All",
    model_filter: str = "All",
    limit: int = 250,
) -> list[dict[str, Any]]:
    """Query inspection history with optional text search and class/model filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if search_query.strip():
        clauses.append("(filename LIKE ? OR predicted_class LIKE ? OR summary_text LIKE ?)")
        pattern = f"%{search_query.strip()}%"
        params.extend([pattern, pattern, pattern])

    if defect_filter and defect_filter != "All":
        clauses.append("predicted_class = ?")
        params.append(defect_filter)

    if model_filter and model_filter != "All":
        clauses.append("model_name = ?")
        params.append(model_filter)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT * FROM inspections
        {where_sql}
        ORDER BY id DESC
        LIMIT ?
    """
    params.append(int(limit))

    with db_session(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_inspection_by_id(db_path: str | Path, inspection_id: int) -> dict[str, Any] | None:
    """Retrieve a single inspection record by primary key ID."""
    init_db(db_path)
    with db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM inspections WHERE id = ?", (int(inspection_id),)).fetchone()
    return _row_to_dict(row) if row else None


def delete_inspection(db_path: str | Path, inspection_id: int) -> bool:
    """Delete an inspection record by ID; returns True if a row was removed."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.execute("DELETE FROM inspections WHERE id = ?", (int(inspection_id),))
        return cursor.rowcount > 0


def export_history_csv(db_path: str | Path) -> str:
    """Export all stored inspection records as a CSV string."""
    records = list_inspections(db_path, limit=10000)
    output = io.StringIO()
    fieldnames = [
        "id",
        "timestamp",
        "filename",
        "image_width",
        "image_height",
        "model_name",
        "predicted_class",
        "confidence",
        "gradcam_generated",
        "gradcam_layer",
        "probabilities_json",
        "summary_text",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for rec in records:
        writer.writerow({key: rec.get(key, "") for key in fieldnames})
    return output.getvalue()
