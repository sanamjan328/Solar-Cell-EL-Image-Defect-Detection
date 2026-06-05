"""
Shared pytest fixtures for the Solar EL Defect Inspector test suite.

Provides:
  tiny_jpeg     — 16×16 grayscale JPEG bytes (valid for all upload tests)
  db_session    — isolated in-memory SQLite session, fresh per test
  stub_pipeline — Pipeline with no real models, writes to a tmp dir
  client        — FastAPI TestClient with test DB + stub pipeline injected

The ``client`` fixture patches away init_db() and get_default_pipeline() so
tests never touch the production SQLite file or real model weights.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is on sys.path so that ``src.*`` imports work regardless
# of how pytest is invoked (e.g. ``uv run pytest tests/`` from project root).
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool

from src.api.main import app
from src.db.models import Base
from src.db.session import get_db
from src.inference.pipeline import Pipeline, PipelineConfig


# ── Image fixture ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def tiny_jpeg() -> bytes:
    """Return 16×16 grayscale JPEG bytes — the smallest valid EL image for tests."""
    buf = io.BytesIO()
    arr = np.zeros((16, 16), dtype=np.uint8)
    # Add some non-uniform pixels so CLAHE has something to work with
    arr[4:12, 4:12] = 128
    Image.fromarray(arr, mode="L").save(buf, format="JPEG")
    return buf.getvalue()


# ── Database fixture ──────────────────────────────────────────────────────────


@pytest.fixture
def db_session() -> Session:
    """Fresh in-memory SQLite session; schema created and torn down per test."""
    # StaticPool keeps a single connection so all accesses see the same in-memory DB.
    # Without it, each connection would get a fresh (empty) :memory: database.
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


# ── Pipeline fixture ──────────────────────────────────────────────────────────


@pytest.fixture
def stub_pipeline(tmp_path) -> Pipeline:
    """Pipeline with no classifier or detector; writes annotated images to tmp_path.

    ``classifier_checkpoint=None`` and ``detector_weights=None`` make the
    Pipeline skip model loading entirely — _classify() returns empty results
    and _detect() returns [].  This keeps tests fast and model-file-free.
    """
    cfg = PipelineConfig(
        classifier_checkpoint=None,
        detector_weights=None,
        uploads_dir=str(tmp_path / "uploads"),
        device="cpu",
        severity_threshold=50.0,
    )
    return Pipeline(cfg)


# ── API client fixture ────────────────────────────────────────────────────────


@pytest.fixture
def client(db_session: Session, stub_pipeline: Pipeline, monkeypatch) -> TestClient:
    """FastAPI TestClient wired to an in-memory DB and a stub Pipeline.

    Patches applied during setup:
      src.api.main.init_db             → no-op (avoids touching dev SQLite file)
      src.api.main.get_default_pipeline → returns stub_pipeline (no model loading)

    The ``get_db`` FastAPI dependency is overridden to yield the test DB session.
    Both overrides are restored automatically after each test.
    """
    monkeypatch.setattr("src.api.main.init_db", lambda: None)
    monkeypatch.setattr("src.api.main.get_default_pipeline", lambda: stub_pipeline)

    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c

    app.dependency_overrides.clear()
