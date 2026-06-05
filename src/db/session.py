"""
SQLAlchemy engine and session factory.

DATABASE_URL env var controls the backend:
    sqlite:///./solar_inspection.db   (default, development)
    postgresql://user:pw@host/db      (production)
"""

from __future__ import annotations

import os
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

DATABASE_URL: str = os.getenv(
    "DATABASE_URL", "sqlite:///./solar_inspection.db"
)

# check_same_thread=False is SQLite-only; harmless for PostgreSQL
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=_connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all tables if they do not exist. Call once at startup."""
    from src.db.models import Base  # noqa: PLC0415  (avoid circular at module level)

    Base.metadata.create_all(engine)
    _ensure_runtime_columns()


def _ensure_runtime_columns() -> None:
    """Apply lightweight SQLite-compatible runtime migrations for new JSON fields."""
    if not DATABASE_URL.startswith("sqlite"):
        return

    with engine.begin() as conn:
        columns = conn.exec_driver_sql("PRAGMA table_info(inspections)").fetchall()
        existing = {col[1] for col in columns}
        if "analysis_summary" not in existing:
            conn.exec_driver_sql("ALTER TABLE inspections ADD COLUMN analysis_summary JSON")
