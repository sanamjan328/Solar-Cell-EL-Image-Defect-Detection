from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from src.api.schemas import InspectionResponse
from src.db import crud
from src.db.session import get_db

router = APIRouter(tags=["inspect"])

_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/tiff"}


@router.post(
    "/api/inspect",
    response_model=InspectionResponse,
    summary="Inspect a single EL image",
)
async def inspect_image(
    request: Request,
    file: UploadFile = File(..., description="EL cell image (JPEG/PNG)"),
    db: Session = Depends(get_db),
) -> InspectionResponse:
    """Run the full ML pipeline on one uploaded image and persist the result.

    - Decodes image bytes → CLAHE → classify (12-class) → detect (YOLO)
    - Annotates the image with bounding boxes and saves to ``outputs/uploads/``
    - Computes a 0–100 severity score and PASS/FAIL verdict
    - Persists an ``Inspection`` row in the database
    - Returns the result dict plus ``inspection_id``
    """
    if file.content_type and file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported image type '{file.content_type}'. "
                   f"Accepted: {sorted(_ALLOWED_CONTENT_TYPES)}",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    pipeline = request.app.state.pipeline
    result = pipeline.run(image_bytes, file.filename or "upload.jpg")

    inspection = crud.create_inspection(db, file.filename or "upload.jpg", "dashboard", result)
    return InspectionResponse(**result, inspection_id=inspection.id)
