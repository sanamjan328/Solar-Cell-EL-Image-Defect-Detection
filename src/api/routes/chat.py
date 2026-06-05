from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from src.api.schemas import ChatImageResponse, ChatTextResponse
from src.chatbot.agent import chat_text_only, chat_with_image
from src.db.session import get_db

router = APIRouter(tags=["chat"])


@router.post(
    "/api/chat",
    summary="Chatbot turn — with or without an image",
    response_model=ChatImageResponse | ChatTextResponse,
)
async def chat(
    request: Request,
    message: Annotated[str, Form(description="User question or history query")],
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
    if image is not None:
        image_bytes = await image.read()
        pipeline = request.app.state.pipeline
        result = chat_with_image(image_bytes, image.filename or "upload.jpg", message, db,
                                 pipeline=pipeline)
        return ChatImageResponse(**result)

    answer = chat_text_only(message, db)
    return ChatTextResponse(answer=answer)
