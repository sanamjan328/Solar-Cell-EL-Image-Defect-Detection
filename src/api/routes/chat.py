from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from sqlalchemy.orm import Session

from src.api.schemas import (
    ChatHistoryResponse,
    ChatImageResponse,
    ChatMessageRecord,
    ChatTextResponse,
)
from src.chatbot.agent import chat_text_only, chat_with_image
from src.db import crud
from src.db.session import get_db

router = APIRouter(tags=["chat"])


@router.post(
    "/api/chat",
    summary="Chatbot turn — with or without an image",
    response_model=ChatImageResponse | ChatTextResponse,
)
async def chat(
    request: Request,
    message: Annotated[str | None, Form(description="User question or history query")] = None,
    image: Annotated[UploadFile | None, File(description="Optional EL image")] = None,
    db: Session = Depends(get_db),
) -> ChatImageResponse | ChatTextResponse:
    """Handle one chatbot turn.

    **With image** — runs the full inspection pipeline, then calls gpt-4o-mini
    to interpret the results in plain language. Returns the pipeline output
    plus the model's answer and the DB inspection ID.

    **Without image** — fetches the 20 most recent inspection records and
    uses them as context to answer history / trend questions such as
    "What was my worst result this month?" or "Show me all crack failures."
    """
    normalized_message = (message or "").strip()

    if image is not None:
        image_bytes = await image.read()
        pipeline = request.app.state.pipeline
        result = chat_with_image(image_bytes, image.filename or "upload.jpg", normalized_message, db,
                                 pipeline=pipeline)
        return ChatImageResponse(**result)

    answer = chat_text_only(normalized_message, db)
    return ChatTextResponse(answer=answer)


@router.get(
    "/api/chat/history",
    response_model=ChatHistoryResponse,
    summary="Get persisted chat history",
)
def get_chat_history(
    limit: int = Query(100, ge=1, le=500, description="Maximum chat messages to return"),
    inspection_id: int | None = Query(None, description="Optional inspection filter"),
    year: int | None = Query(None, ge=2000, le=2100, description="Filter by year (e.g. 2026)"),
    month: int | None = Query(None, ge=1, le=12, description="Filter by month (1–12)"),
    day: int | None = Query(None, ge=1, le=31, description="Filter by day of month (1–31)"),
    db: Session = Depends(get_db),
) -> ChatHistoryResponse:
    if inspection_id is not None:
        rows = crud.get_chat_messages_for_inspection(db, inspection_id=inspection_id, limit=limit)
    else:
        rows = crud.get_chat_history(db, limit=limit, year=year, month=month, day=day)
    return ChatHistoryResponse(
        count=len(rows),
        items=[ChatMessageRecord.model_validate(row) for row in rows],
    )
