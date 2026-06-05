"""
GET /api/reports/{inspection_id}  — serve or generate an HTML inspection report.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy.orm import Session

from src.db import crud
from src.db.session import get_db
from src.report.generator import render_inspection_report

router = APIRouter(tags=["reports"])

_REPORTS_DIR = Path("outputs/reports")
_REPORTS_DIR.mkdir(parents=True, exist_ok=True)


@router.get(
    "/api/reports/{inspection_id}",
    response_class=HTMLResponse,
    response_model=None,
    summary="Get or generate an HTML inspection report",
)
def get_report(
    inspection_id: int,
    db: Session = Depends(get_db),
):
    """Return the HTML inspection report for a given inspection ID.

    If a report has already been generated and saved to ``outputs/reports/``,
    that file is returned directly (no regeneration).  Otherwise a new report
    is generated, saved to disk, and the DB row is updated with the path.

    """
    row = crud.get_inspection_by_id(db, inspection_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Inspection {inspection_id} not found.")

    # Return cached file if it exists
    if row.report_path:
        cached = Path(row.report_path)
        if cached.exists():
            return FileResponse(str(cached), media_type="text/html")

    # Generate, save, update DB
    report_html = render_inspection_report(row)
    report_path = _REPORTS_DIR / f"{inspection_id}.html"
    report_path.write_text(report_html, encoding="utf-8")
    crud.update_inspection_report(db, inspection_id, str(report_path))

    return HTMLResponse(content=report_html)
