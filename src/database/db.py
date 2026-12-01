"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.utils.helpers import resolve_path


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    filename TEXT NOT NULL,
    image_width INTEGER,
    image_height INTEGER,
    model_name TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities_json TEXT NOT NULL,
    summary_text TEXT NOT NULL,
    gradcam_generated INTEGER NOT NULL DEFAULT 0,
    gradcam_layer TEXT,
    saved_image_path TEXT
);
"""


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory enabled."""
    target = resolve_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection, commit on success, and always close the handle on exit.

    Closing explicitly avoids Windows file-lock errors (WinError 32) on temporary/local DB files.
    """
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path) -> Path:
    """Initialize the SQLite database and create the inspections table if missing."""
    target = resolve_path(db_path)
    with db_session(target) as conn:
        conn.executescript(SCHEMA_SQL)
    return target
