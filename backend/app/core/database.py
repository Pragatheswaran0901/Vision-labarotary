"""Thread-safe SQLite metadata persistence for datasets, experiments, and predictions."""

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from app.core.config import settings


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    version_number INTEGER NOT NULL,
    manifest_hash TEXT NOT NULL UNIQUE,
    source_type TEXT NOT NULL,
    source_name TEXT NOT NULL,
    total_accepted INTEGER NOT NULL DEFAULT 0,
    total_rejected INTEGER NOT NULL DEFAULT 0,
    total_duplicates INTEGER NOT NULL DEFAULT 0,
    cat_count INTEGER NOT NULL DEFAULT 0,
    dog_count INTEGER NOT NULL DEFAULT 0,
    train_count INTEGER NOT NULL DEFAULT 0,
    val_count INTEGER NOT NULL DEFAULT 0,
    test_count INTEGER NOT NULL DEFAULT 0,
    manifest_path TEXT NOT NULL,
    attribution TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS dataset_images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT NOT NULL,
    image_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    label TEXT,
    label_index INTEGER,
    split TEXT,
    sha256 TEXT,
    width INTEGER,
    height INTEGER,
    file_size INTEGER,
    status TEXT NOT NULL,
    reason TEXT DEFAULT '',
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_dataset_images_dataset_split
    ON dataset_images(dataset_id, split, status);

CREATE INDEX IF NOT EXISTS idx_dataset_images_sha256
    ON dataset_images(dataset_id, sha256);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    dataset_manifest_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    hyperparameters_json TEXT NOT NULL,
    architecture_json TEXT NOT NULL,
    random_seed INTEGER NOT NULL,
    current_epoch INTEGER NOT NULL DEFAULT 0,
    total_epochs INTEGER NOT NULL,
    best_epoch INTEGER,
    history_json TEXT NOT NULL DEFAULT '[]',
    val_metrics_json TEXT DEFAULT '{}',
    test_metrics_json TEXT DEFAULT '{}',
    checkpoint_path TEXT NOT NULL,
    duration_seconds REAL NOT NULL DEFAULT 0.0,
    error_message TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL UNIQUE,
    experiment_id TEXT,
    filename TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    dog_probability REAL NOT NULL,
    cat_probability REAL NOT NULL,
    threshold REAL NOT NULL,
    inference_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);
"""


class DatabaseManager:
    """Thread-safe SQLite database wrapper."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path or settings.DB_PATH
        self._lock = threading.RLock()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def set_db_path(self, db_path: Path) -> None:
        with self._lock:
            self._db_path = db_path

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def init_db(self) -> None:
        """Create tables and indexes if they do not already exist."""
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    def check_health(self) -> bool:
        """Return True if database responds to a simple query."""
        try:
            with self.connection() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def fetch_one(self, query: str, params: tuple[Any, ...] = ()) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute(query, params).fetchone()
            return dict(row) if row is not None else None

    def fetch_all(self, query: str, params: tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> int:
        with self.connection() as conn:
            cursor = conn.execute(query, params)
            return cursor.rowcount


db = DatabaseManager()
