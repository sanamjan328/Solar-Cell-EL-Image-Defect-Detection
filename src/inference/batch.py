"""
Batch inspection: run the pipeline over a list of (filename, bytes) pairs.

Usage — standalone (no DB write):
    from src.inference.batch import run_batch
    results = run_batch([("cell_001.jpg", bytes_1), ("cell_002.jpg", bytes_2)])

Usage — with DB persistence (API / dashboard):
    from src.inference.batch import run_batch
    from src.db.session import SessionLocal

    db = SessionLocal()
    results = run_batch(files, db=db, source="dashboard")
    db.close()

Each result dict in the returned list extends the pipeline output with:
    inspection_id   int | None   — DB primary key if db was provided
    index           int          — 0-based position in the input list
    filename        str          — original filename
    error           str | None   — set if this image failed; other fields absent
"""

from __future__ import annotations

import traceback
from typing import TYPE_CHECKING

from src.inference.pipeline import Pipeline, get_default_pipeline

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def run_batch(
    files: list[tuple[str, bytes]],
    *,
    db: Session | None = None,
    source: str = "dashboard",
    pipeline: Pipeline | None = None,
) -> list[dict]:
    """Inspect every (filename, image_bytes) pair sequentially.

    Args:
        files:    List of (filename, raw_bytes) tuples.
        db:       Optional SQLAlchemy session. When provided, each result is
                  persisted via ``crud.create_inspection`` and the returned
                  dict includes ``inspection_id``.
        source:   DB source tag — ``"dashboard"`` or ``"chatbot"``.
        pipeline: Pre-loaded Pipeline instance. Defaults to the process-level
                  singleton so models are not reloaded between calls.

    Returns:
        List of result dicts in the same order as ``files``.  Failed images
        have ``{"index", "filename", "error"}`` instead of the full result.
    """
    if pipeline is None:
        pipeline = get_default_pipeline()

    results: list[dict] = []

    for idx, (filename, image_bytes) in enumerate(files):
        try:
            result = pipeline.run(image_bytes, filename)
        except Exception:
            results.append({
                "index": idx,
                "filename": filename,
                "error": traceback.format_exc(limit=3),
            })
            continue

        result["index"] = idx
        result["filename"] = filename
        result["inspection_id"] = None

        if db is not None:
            try:
                from src.db import crud  # noqa: PLC0415
                inspection = crud.create_inspection(db, filename, source, result)
                result["inspection_id"] = inspection.id
            except Exception:
                result["db_error"] = traceback.format_exc(limit=3)

        results.append(result)

    return results


def run_batch_summary(results: list[dict]) -> dict:
    """Aggregate a batch result list into a summary dict.

    Returns:
        total, passed, failed, error_count, avg_severity, results
    """
    successful = [r for r in results if "error" not in r]
    failed_pf = [r for r in successful if r.get("pass_fail") == "FAIL"]
    errors = [r for r in results if "error" in r]
    severities = [r["severity_score"] for r in successful if r.get("severity_score") is not None]

    return {
        "total": len(results),
        "passed": len(successful) - len(failed_pf),
        "failed": len(failed_pf),
        "error_count": len(errors),
        "avg_severity": round(sum(severities) / len(severities), 1) if severities else 0.0,
        "results": results,
    }
