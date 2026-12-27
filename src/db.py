"""Lightweight SQLite data access layer enforcing the relational schema."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from config.settings import DB_PATH, SQL_SCHEMA_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and row dict access enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and rolls back on exception."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH, schema_path: Path = SQL_SCHEMA_PATH) -> None:
    """Initialize SQL tables from sql/schema.sql."""
    schema_sql = schema_path.read_text(encoding="utf-8")
    with db_session(db_path) as conn:
        conn.executescript(schema_sql)


def write_dataframe(
    df: pd.DataFrame,
    table_name: str,
    db_path: Path = DB_PATH,
    replace: bool = True,
) -> int:
    """Persist a DataFrame into an existing SQL table."""
    allowed_tables = {"transactions", "loan_applications", "policy_documents", "audit_events"}
    if table_name not in allowed_tables:
        raise ValueError(f"Unsupported table name: {table_name}")

    with db_session(db_path) as conn:
        if replace:
            conn.execute(f"DELETE FROM {table_name}")
        df.to_sql(table_name, conn, if_exists="append", index=False)
    return len(df)


def read_table(table_name: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load an entire table from SQLite into a pandas DataFrame."""
    allowed_tables = {"transactions", "loan_applications", "policy_documents", "audit_events"}
    if table_name not in allowed_tables:
        raise ValueError(f"Unsupported table name: {table_name}")

    with get_connection(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)


def log_audit_event(
    endpoint: str,
    event_type: str,
    advisory_outcome: str,
    model_name: str | None = None,
    model_version: str | None = None,
    input_reference_id: str | None = None,
    risk_or_confidence: float | None = None,
    metadata: dict[str, Any] | None = None,
    db_path: Path = DB_PATH,
) -> str:
    """Record a PII-free advisory audit event in the audit_events table."""
    init_db(db_path)
    event_id = f"AUD-{uuid.uuid4().hex[:12].upper()}"
    ts = datetime.now(timezone.utc).isoformat()
    metadata_json = json.dumps(metadata or {}, ensure_ascii=True)

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_events (
                event_id, timestamp, endpoint, event_type,
                model_name, model_version, input_reference_id,
                risk_or_confidence, advisory_outcome, human_review_required, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                event_id,
                ts,
                endpoint,
                event_type,
                model_name,
                model_version,
                input_reference_id,
                None if risk_or_confidence is None else float(risk_or_confidence),
                advisory_outcome,
                metadata_json,
            ),
        )
    return event_id


def count_rows(db_path: Path = DB_PATH) -> dict[str, int]:
    """Return row counts for all core tables."""
    tables = ("transactions", "loan_applications", "policy_documents", "audit_events")
    counts: dict[str, int] = {}
    with get_connection(db_path) as conn:
        for table in tables:
            row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            counts[table] = int(row["n"])
    return counts
