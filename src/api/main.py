"""
FastAPI application factory for the Solar EL Defect Inspector API.

Startup sequence (lifespan):
  1. ``init_db()``      — create tables if they don't exist
  2. ``pipeline.load()``— load classifier + detector into memory once
  3. Mount static files at /static/uploads (annotated images)

Routes:
  GET  /health                  — liveness probe
  POST /api/inspect             — single-image inspection
  POST /api/batch               — multi-image batch inspection
  POST /api/chat                — chatbot turn (with or without image)
  GET  /api/history             — paginated inspection history
  GET  /api/history/{id}        — single inspection detail
  GET  /api/reports/{id}        — HTML inspection report

Interactive docs:  http://localhost:8000/docs
"""

from __future__ import annotations

from pathlib import Path

# Load .env before any local import that reads env vars at module level
# (e.g. src/db/session.py reads DATABASE_URL on import).
from dotenv import load_dotenv

load_dotenv(Path(__file__).parents[2] / ".env", override=True)

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.routes import batch, chat, health, history, inspect, reports
from src.db.session import init_db
from src.inference.pipeline import get_default_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and init DB before the first request; clean up on shutdown."""
    # Database
    init_db()

    # ML models — load once, reuse for every request
    pipeline = get_default_pipeline()
    pipeline.load()
    app.state.pipeline = pipeline

    print(
        f"[startup] classifier={'loaded' if pipeline._cls_model else 'absent'}  "
        f"detector={'loaded' if pipeline._det_model else 'absent'}"
    )
    yield
    # Nothing to release for MPS/CPU inference; add model.cpu() here if needed.


def create_app() -> FastAPI:
    app = FastAPI(
        title="Solar EL Defect Inspector",
        version="0.1.0",
        description=(
            "REST API for electroluminescence solar-cell defect detection. "
            "Provides single-image inspection, batch processing, an AI chatbot, "
            "and inspection history."
        ),
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    # Allow all origins in development.  Lock down to the frontend origin
    # (e.g. http://localhost:3000) when deploying to production.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Static files ──────────────────────────────────────────────────────────
    # Annotated images written by the pipeline are served here.
    # URL: /static/uploads/<uuid>_<filename>.jpg
    uploads_dir = Path("outputs/uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(health.router)
    app.include_router(inspect.router)
    app.include_router(batch.router)
    app.include_router(chat.router)
    app.include_router(history.router)
    app.include_router(reports.router)

    return app


# Module-level app instance — used by uvicorn and FastAPI TestClient.
app = create_app()
