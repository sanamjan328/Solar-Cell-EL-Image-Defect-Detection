"""
SQLAlchemy ORM models for the inspection database.

Tables:
    inspections  — one row per image inspected (chatbot or dashboard upload)
    chat_messages — full chat log; each turn optionally linked to an inspection

Initialize schema:
    from src.db.models import Base
    from src.db.session import engine
    Base.metadata.create_all(engine)
"""

from __future__ import annotations

import datetime

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.dialects.sqlite import JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Inspection(Base):
    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow, index=True
    )

    # Image
    image_filename: Mapped[str] = mapped_column(String, nullable=False)
    image_path: Mapped[str] = mapped_column(String, nullable=False)
    annotated_image_url: Mapped[str | None] = mapped_column(String, nullable=True)

    # Origin
    source: Mapped[str] = mapped_column(String, default="chatbot")  # "chatbot" | "dashboard"
    user_question: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Classification output
    top_class: Mapped[str | None] = mapped_column(String, nullable=True)
    top_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    all_classes: Mapped[list | None] = mapped_column(JSON, nullable=True)

    # Detection output
    detections: Mapped[list | None] = mapped_column(JSON, nullable=True)
    analysis_summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # Derived
    severity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    pass_fail: Mapped[str | None] = mapped_column(String, nullable=True)

    # Report + chatbot answer (populated later)
    report_path: Mapped[str | None] = mapped_column(String, nullable=True)
    chatbot_answer: Mapped[str | None] = mapped_column(Text, nullable=True)


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow
    )
    role: Mapped[str] = mapped_column(String)              # "user" | "assistant"
    content: Mapped[str] = mapped_column(Text)
    inspection_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    image_path: Mapped[str | None] = mapped_column(String, nullable=True)
