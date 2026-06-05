from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from src.api.schemas import (
    DeleteInspectionsRequest,
    DeleteInspectionsResponse,
    HistoryListResponse,
    InspectionRecord,
)
from src.db import crud
from src.db.session import get_db

router = APIRouter(tags=["history"])


@router.get(
    "/api/history",
    response_model=HistoryListResponse,
    summary="List inspection records",
)
def list_inspections(
    limit: int = Query(50, ge=1, le=200, description="Max rows to return"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    source: str | None = Query(None, description="Filter: 'chatbot' or 'dashboard'"),
    pass_fail: str | None = Query(None, description="Filter: 'PASS' or 'FAIL'"),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    """Return a paginated, optionally filtered list of past inspections.

    Ordered by ``created_at`` descending (most recent first).
    Use ``offset`` for cursor-based pagination in the dashboard history table.
    """
    rows = crud.get_inspections(db, limit=limit, offset=offset,
                                source=source, pass_fail=pass_fail)
    return HistoryListResponse(
        count=len(rows),
        items=[InspectionRecord.model_validate(r) for r in rows],
    )


@router.delete(
    "/api/history",
    response_model=DeleteInspectionsResponse,
    summary="Delete inspection records by ID",
)
def delete_inspections(
    body: DeleteInspectionsRequest,
    db: Session = Depends(get_db),
) -> DeleteInspectionsResponse:
    """Permanently delete one or more inspection records."""
    if not body.ids:
        raise HTTPException(status_code=422, detail="No IDs provided.")
    deleted = crud.delete_inspections(db, body.ids)
    return DeleteInspectionsResponse(deleted=deleted)


@router.get(
    "/api/history/{inspection_id}",
    response_model=InspectionRecord,
    summary="Get a single inspection record",
)
def get_inspection(
    inspection_id: int,
    db: Session = Depends(get_db),
) -> InspectionRecord:
    """Return the full record for one inspection, including the chatbot answer
    and report path if they have been populated.
    """
    row = crud.get_inspection_by_id(db, inspection_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Inspection {inspection_id} not found.")
    return InspectionRecord.model_validate(row)
