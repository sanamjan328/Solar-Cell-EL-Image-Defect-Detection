"""
CRUD helpers for the inspection database.

All functions accept a SQLAlchemy Session and return ORM objects or None.
No business logic lives here — only read/write operations.
"""

from __future__ import annotations

from sqlalchemy import extract
from sqlalchemy.orm import Session

from .models import ChatMessage, Inspection


def create_inspection(
    db: Session,
    filename: str,
    source: str,
    result: dict,
    user_question: str | None = None,
) -> Inspection:
    """Persist a pipeline result dict and return the saved Inspection row.

    ``result`` is the dict returned by ``run_inspection()`` and contains
    image_path, annotated_image_url, top_class, top_confidence, all_classes,
    detections, severity_score, and pass_fail.
    """
    row = Inspection(
        image_filename=filename,
        image_path=result.get("image_path", ""),
        annotated_image_url=result.get("annotated_image_url"),
        source=source,
        user_question=user_question,
        top_class=result.get("top_class"),
        top_confidence=result.get("top_confidence"),
        all_classes=result.get("all_classes"),
        detections=result.get("detections"),
        analysis_summary=result.get("analysis_summary"),
        severity_score=result.get("severity_score"),
        pass_fail=result.get("pass_fail"),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def update_inspection_answer(
    db: Session, inspection_id: int, answer: str
) -> None:
    """Store the chatbot's answer on an existing Inspection row."""
    row = db.get(Inspection, inspection_id)
    if row is None:
        return
    row.chatbot_answer = answer
    db.commit()


def update_inspection_report(
    db: Session, inspection_id: int, report_path: str
) -> None:
    """Record the path of a generated HTML/PDF report."""
    row = db.get(Inspection, inspection_id)
    if row is None:
        return
    row.report_path = report_path
    db.commit()


def get_inspections(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    source: str | None = None,
    pass_fail: str | None = None,
) -> list[Inspection]:
    """Return a paginated, optionally filtered list of inspections."""
    q = db.query(Inspection).order_by(Inspection.created_at.desc())
    if source:
        q = q.filter(Inspection.source == source)
    if pass_fail:
        q = q.filter(Inspection.pass_fail == pass_fail)
    return q.offset(offset).limit(limit).all()


def get_inspection_by_id(db: Session, inspection_id: int) -> Inspection | None:
    return db.get(Inspection, inspection_id)


def delete_inspections(db: Session, ids: list[int]) -> int:
    """Delete inspections by ID list. Returns number of rows deleted."""
    deleted = db.query(Inspection).filter(Inspection.id.in_(ids)).delete(synchronize_session=False)
    db.commit()
    return deleted


def get_recent_inspections(db: Session, limit: int = 20) -> list[Inspection]:
    """Return the most recent inspections (used for chatbot history context)."""
    return (
        db.query(Inspection)
        .order_by(Inspection.created_at.desc())
        .limit(limit)
        .all()
    )


def save_chat_message(
    db: Session,
    role: str,
    content: str,
    inspection_id: int | None = None,
    image_path: str | None = None,
) -> ChatMessage:
    msg = ChatMessage(
        role=role,
        content=content,
        inspection_id=inspection_id,
        image_path=image_path,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def get_chat_history(
    db: Session,
    limit: int = 100,
    year: int | None = None,
    month: int | None = None,
    day: int | None = None,
) -> list[ChatMessage]:
    q = db.query(ChatMessage).order_by(ChatMessage.created_at.asc())
    if year is not None:
        q = q.filter(extract("year", ChatMessage.created_at) == year)
    if month is not None:
        q = q.filter(extract("month", ChatMessage.created_at) == month)
    if day is not None:
        q = q.filter(extract("day", ChatMessage.created_at) == day)
    return q.limit(limit).all()


def get_chat_messages_for_inspection(
    db: Session,
    inspection_id: int,
    limit: int = 50,
) -> list[ChatMessage]:
    return (
        db.query(ChatMessage)
        .filter(ChatMessage.inspection_id == inspection_id)
        .order_by(ChatMessage.created_at.asc())
        .limit(limit)
        .all()
    )
