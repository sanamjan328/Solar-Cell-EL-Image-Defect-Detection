from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from src.api.schemas import BatchItemResult, BatchResponse
from src.db.session import get_db
from src.inference.batch import run_batch, run_batch_summary

router = APIRouter(tags=["batch"])

_MAX_IMAGES = 100


@router.post(
    "/api/batch",
    response_model=BatchResponse,
    summary="Inspect multiple EL images",
)
async def batch_inspect(
    request: Request,
    images: list[UploadFile] = File(..., description="One or more EL cell images"),
    db: Session = Depends(get_db),
) -> BatchResponse:
    """Inspect a batch of images sequentially and persist every result.

    Images that fail (corrupt bytes, decode error) are captured as error entries
    in the results list — they do not abort the rest of the batch.

    Returns aggregated pass/fail counts, average severity, and per-image results.
    """
    if not images:
        raise HTTPException(status_code=400, detail="No images uploaded.")
    if len(images) > _MAX_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many images ({len(images)}). Maximum per request: {_MAX_IMAGES}.",
        )

    files = [(f.filename or f"image_{i}.jpg", await f.read()) for i, f in enumerate(images)]

    pipeline = request.app.state.pipeline
    results = run_batch(files, db=db, source="dashboard", pipeline=pipeline)
    summary = run_batch_summary(results)

    # Coerce raw dicts into BatchItemResult — errors have a subset of fields
    item_models = [BatchItemResult(**r) for r in summary["results"]]

    return BatchResponse(
        total=summary["total"],
        passed=summary["passed"],
        failed=summary["failed"],
        error_count=summary["error_count"],
        avg_severity=summary["avg_severity"],
        results=item_models,
    )
