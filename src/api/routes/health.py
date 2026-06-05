from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from src.api.schemas import HealthResponse
from src.db.session import get_db

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
def health(request: Request, db: Session = Depends(get_db)) -> HealthResponse:
    """Returns 200 when the service is ready to accept requests.

    Checks both ML models and the database connection.
    Used by Docker healthcheck and load balancers.
    """
    pipeline = getattr(request.app.state, "pipeline", None)

    db_ok = True
    try:
        db.execute(__import__("sqlalchemy").text("SELECT 1"))
    except Exception:
        db_ok = False

    return HealthResponse(
        status="ok",
        classifier_loaded=pipeline is not None and pipeline._cls_model is not None,
        detector_loaded=pipeline is not None and pipeline._det_model is not None,
        db_ok=db_ok,
    )
