"""
Pydantic request / response models shared across all API routes.

All ORM-backed models use ``model_config = ConfigDict(from_attributes=True)``
(Pydantic v2) so SQLAlchemy row objects can be passed directly to the
serializer without manual conversion.
"""

from __future__ import annotations

import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

# ── Building blocks ───────────────────────────────────────────────────────────

class DetectionItem(BaseModel):
    """One bounding-box detection from the YOLO detector."""
    label: str
    bbox: list[int]   # [xmin, ymin, xmax, ymax] in original-image pixels
    conf: float


class ClassItem(BaseModel):
    """One entry in the classifier's per-class probability list."""
    class_name: str
    confidence: float


class MeasurementItem(BaseModel):
    metric: str
    value: float
    unit: str
    calibrated: bool = False


class ContourItem(BaseModel):
    label: str
    bbox: list[int]
    area_px: float
    perimeter_px: float
    point_count: int
    measurements: list[MeasurementItem] = []


class AnalysisSummary(BaseModel):
    contour_count: int = 0
    calibration_note: str | None = None
    contours: list[ContourItem] = []


# ── Pipeline result (shared base) ─────────────────────────────────────────────

class InspectionResult(BaseModel):
    """Core pipeline output — returned by /api/inspect and embedded in chat."""
    image_path: str
    annotated_image_url: str
    top_class: str | None = None
    top_confidence: float | None = None
    all_classes: list[ClassItem] = []
    detections: list[DetectionItem] = []
    analysis_summary: AnalysisSummary | None = None
    severity_score: float = 0.0
    pass_fail: str = "PASS"


class InspectionResponse(InspectionResult):
    """Single-image inspection result with DB row ID — for POST /api/inspect."""
    inspection_id: int


# ── Chat responses ─────────────────────────────────────────────────────────────

class ChatImageResponse(InspectionResult):
    """Vision-turn response: pipeline result + model answer — for POST /api/chat (with image)."""
    answer: str
    inspection_id: int


class ChatTextResponse(BaseModel):
    """Text-only turn response — for POST /api/chat (no image)."""
    answer: str


# ── Batch ─────────────────────────────────────────────────────────────────────

class BatchItemResult(BaseModel):
    """One image result inside a batch response."""
    index: int
    filename: str
    inspection_id: int | None = None
    # Pipeline fields — absent when error is set
    image_path: str | None = None
    annotated_image_url: str | None = None
    top_class: str | None = None
    top_confidence: float | None = None
    all_classes: list[ClassItem] = []
    detections: list[DetectionItem] = []
    severity_score: float | None = None
    pass_fail: str | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    """Aggregated result for POST /api/batch."""
    total: int
    passed: int
    failed: int
    error_count: int
    avg_severity: float
    results: list[BatchItemResult]


# ── History / DB records ──────────────────────────────────────────────────────

class InspectionRecord(BaseModel):
    """Full inspection row serialised from the ORM model."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime.datetime
    image_filename: str
    image_path: str
    annotated_image_url: str | None = None
    source: str
    user_question: str | None = None
    top_class: str | None = None
    top_confidence: float | None = None
    all_classes: list[Any] | None = None
    detections: list[Any] | None = None
    analysis_summary: dict[str, Any] | None = None
    severity_score: float | None = None
    pass_fail: str | None = None
    chatbot_answer: str | None = None
    report_path: str | None = None


class ChatMessageRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime.datetime
    role: str
    content: str
    inspection_id: int | None = None
    image_path: str | None = None


class ChatHistoryResponse(BaseModel):
    count: int
    items: list[ChatMessageRecord]


class HistoryListResponse(BaseModel):
    """Paginated inspection list — for GET /api/history."""
    count: int
    items: list[InspectionRecord]


class DeleteInspectionsRequest(BaseModel):
    ids: list[int]


class DeleteInspectionsResponse(BaseModel):
    deleted: int


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    classifier_loaded: bool
    detector_loaded: bool
    db_ok: bool
