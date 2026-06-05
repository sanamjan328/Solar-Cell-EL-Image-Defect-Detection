"""
OpenAI chatbot agent for EL defect inspection.

Two entry points:
  chat_with_image(image_bytes, filename, question, db)
      Runs the full inspection pipeline on the uploaded image, then asks
      gpt-4o-mini to interpret the results in response to the user's question.
      Persists the inspection row, the chatbot answer, and both chat turns.

  chat_text_only(message, db)
      History / trend query with no image.  Fetches recent inspection records
      from the DB, formats them as context, and answers via gpt-4o-mini.

Uses the OpenAI Responses API (openai >= 2.x):
  client.responses.create(model=..., instructions=..., input=[...])
  response.output_text  — convenience property that extracts all text blocks
"""

from __future__ import annotations

import base64
import json
import os
from functools import lru_cache
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

load_dotenv()

SYSTEM_PROMPT = """\
You are an expert solar cell defect analysis assistant.
Automated inspection results (classification + detection) are provided as context.

When an image is uploaded:
1. Interpret the detected defects in plain language — describe what you see and \
where defects are located.
2. Explain the likely impact on cell power output and long-term reliability.
3. Recommend a clear next step: MONITOR (minor defect, re-inspect in 6 months), \
REPAIR (significant defect, schedule service), or REJECT (critical defect, \
remove from service immediately).

When no image is uploaded (history / trend query):
- Answer using only the database context provided in the user message.
- Reference inspection IDs and dates where relevant.
- Summarise trends across multiple inspections if the question asks for them.

Be concise, factual, and do not speculate beyond the data provided.\
"""

MODEL = "gpt-4o-mini"
MAX_TOKENS = 1024


@lru_cache(maxsize=1)
def get_client():
    """Return the cached OpenAI client.  Reads OPENAI_API_KEY from the environment."""
    import openai  # noqa: PLC0415
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise OSError(
            "OPENAI_API_KEY is not set. "
            "Copy .env.example → .env and add your key."
        )
    return openai.OpenAI(api_key=api_key)


def _fallback_text_answer(message: str, db: Session, exc: Exception) -> str:
    """Return a deterministic text-only answer when the OpenAI call fails."""
    from src.chatbot.memory import build_trend_context  # noqa: PLC0415

    trend = build_trend_context(db)
    if trend.get("total", 0) == 0:
        return (
            "I couldn't reach the AI assistant, and there are no saved inspections yet.\n\n"
            f"Please check your OpenAI configuration and try again. Error: {exc}"
        )

    top_classes = trend.get("top_defect_classes") or []
    top_class_text = (
        ", ".join(f"{name} ({count})" for name, count in top_classes[:3])
        if top_classes
        else "n/a"
    )
    return (
        "AI narrative is temporarily unavailable, so here is a database-only summary.\n\n"
        f"Question: {message}\n"
        f"Total inspections: {trend.get('total', 0)}\n"
        f"PASS: {trend.get('passed', 0)} | FAIL: {trend.get('failed', 0)}\n"
        f"Pass rate: {trend.get('pass_rate', 'n/a')}\n"
        f"Average severity: {trend.get('avg_severity', 0)}/100\n"
        f"Most common defect classes: {top_class_text}\n\n"
        f"OpenAI error: {exc}"
    )


# ── Vision turn ───────────────────────────────────────────────────────────────

def chat_with_image(
    image_bytes: bytes,
    filename: str,
    question: str,
    db: Session,
    *,
    pipeline=None,
) -> dict:
    """Inspect image, call gpt-4o-mini with vision, persist everything.

    Args:
        image_bytes: Raw bytes of the uploaded image.
        filename:    Original filename (used for upload path naming).
        question:    User's natural-language question about the image.
        db:          SQLAlchemy session (injected by FastAPI / caller).
        pipeline:    Optional pre-loaded Pipeline instance.  When None the
                     module-level singleton is used.

    Returns:
        The pipeline result dict extended with:
            answer          str   — model's plain-language response
            inspection_id   int   — DB primary key of the saved Inspection row
    """
    from src.db import crud  # noqa: PLC0415
    from src.inference.pipeline import get_default_pipeline  # noqa: PLC0415

    if pipeline is None:
        pipeline = get_default_pipeline()

    # 1. Run ML inspection pipeline
    result = pipeline.run(image_bytes, filename)

    # 2. Persist inspection row (question stored; answer filled in after API call)
    inspection = crud.create_inspection(db, filename, "chatbot", result, question)

    # 3. Build OpenAI Responses API call with vision
    b64 = base64.standard_b64encode(image_bytes).decode()
    data_uri = f"data:image/jpeg;base64,{b64}"

    user_content = [
        {
            "type": "input_image",
            "image_url": data_uri,
        },
        {
            "type": "input_text",
            "text": f"Inspection results:\n{_format_result(result)}\n\nQuestion: {question}",
        },
    ]

    try:
        response = get_client().responses.create(
            model=MODEL,
            instructions=SYSTEM_PROMPT,
            input=[{"role": "user", "content": user_content}],
            max_output_tokens=MAX_TOKENS,
        )
        answer: str = response.output_text
    except Exception as exc:
        conf = result.get("top_confidence") or 0.0
        answer = (
            f"Inspection complete.\n\n"
            f"• Verdict: **{result.get('pass_fail', 'N/A')}**\n"
            f"• Top class: {result.get('top_class', 'n/a')} ({conf:.0%})\n"
            f"• Severity: {result.get('severity_score', 0):.0f}/100\n"
            f"• Detections: {len(result.get('detections', []))}\n\n"
            f"*(AI narrative unavailable — set OPENAI_API_KEY in .env for full analysis. "
            f"Error: {exc})*"
        )

    # 4. Persist answer and both chat turns
    crud.update_inspection_answer(db, inspection.id, answer)
    crud.save_chat_message(db, "user",      question, inspection.id, result["image_path"])
    crud.save_chat_message(db, "assistant", answer,   inspection.id)

    return {**result, "answer": answer, "inspection_id": inspection.id}


# ── Text-only turn ────────────────────────────────────────────────────────────

def chat_text_only(message: str, db: Session) -> str:
    """Answer a history / trend question with no image.

    Fetches recent inspection records, formats them as inline context, and
    lets gpt-4o-mini answer the user's question.  Both turns are saved to the
    chat_messages table (no linked inspection_id).

    Returns:
        The model's plain-text answer string.
    """
    from src.chatbot.memory import build_history_context  # noqa: PLC0415
    from src.chatbot.tools import INSPECTION_TOOLS, dispatch_tool_call  # noqa: PLC0415
    from src.db import crud  # noqa: PLC0415

    context = build_history_context(db)
    user_text = f"{context}\n\nQuestion: {message}"

    try:
        response = get_client().responses.create(
            model=MODEL,
            instructions=SYSTEM_PROMPT,
            input=[{"role": "user", "content": user_text}],
            tools=INSPECTION_TOOLS,
            tool_choice="auto",
            max_output_tokens=MAX_TOKENS,
        )
        answer = getattr(response, "output_text", "") or ""

        function_calls = [
            item
            for item in getattr(response, "output", [])
            if getattr(item, "type", "") == "function_call"
        ]
        if function_calls:
            tool_outputs = []
            for item in function_calls:
                tool_result = dispatch_tool_call(item.name, item.arguments, db)
                tool_outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": tool_result,
                    }
                )

            follow_up = get_client().responses.create(
                model=MODEL,
                instructions=SYSTEM_PROMPT,
                input=[
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": json.dumps(tool_outputs)},
                ],
                max_output_tokens=MAX_TOKENS,
            )
            answer = getattr(follow_up, "output_text", "") or answer
    except Exception as exc:
        answer = _fallback_text_answer(message, db, exc)

    crud.save_chat_message(db, "user",      message)
    crud.save_chat_message(db, "assistant", answer)
    return answer


# ── Private helpers ───────────────────────────────────────────────────────────

def _format_result(r: dict) -> str:
    """Compact text summary of a pipeline result for the model context."""
    top_conf = r.get("top_confidence") or 0.0
    lines = [
        f"Top class   : {r.get('top_class', 'n/a')} ({top_conf:.1%})",
        f"Verdict     : {r.get('pass_fail', 'n/a')}  |  Severity: {r.get('severity_score', 0)}/100",
        f"Detections  : {len(r.get('detections', []))} region(s)",
    ]
    for i, d in enumerate(r.get("detections", [])[:6], 1):
        lines.append(f"  {i}. {d['label']} — conf {d['conf']:.1%}  bbox {d['bbox']}")
    analysis = r.get("analysis_summary") or {}
    contour_count = analysis.get("contour_count", 0)
    if contour_count:
        lines.append(f"Contours    : {contour_count} measured region(s)")
    return "\n".join(lines)
