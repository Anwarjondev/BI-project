from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3


def resolve_vehicle_db_path(args, save_dir):
    db_path = getattr(args, "db_path", None)
    if db_path:
        return Path(db_path)
    return Path(save_dir) / "vehicle_counts.db"


def initialize_vehicle_database(db_path):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as connection:
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS vehicle_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_name TEXT NOT NULL,
                source TEXT,
                counting_approach TEXT,
                frame INTEGER NOT NULL,
                timestamp_ms REAL NOT NULL,
                vehicle_id INTEGER NOT NULL,
                vehicle_type TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS run_summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_name TEXT NOT NULL,
                source TEXT,
                counting_approach TEXT,
                total_count INTEGER NOT NULL,
                count_per_class_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.commit()

    return db_path


def append_vehicle_observations(db_path, rows):
    if not rows:
        return

    with sqlite3.connect(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO vehicle_observations (
                run_name,
                source,
                counting_approach,
                frame,
                timestamp_ms,
                vehicle_id,
                vehicle_type,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        connection.commit()


def append_run_summary(db_path, run_name, source, counting_approach, total_count, count_per_class_json):
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO run_summaries (
                run_name,
                source,
                counting_approach,
                total_count,
                count_per_class_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_name,
                source,
                counting_approach,
                int(total_count),
                count_per_class_json,
                created_at,
            ),
        )
        connection.commit()