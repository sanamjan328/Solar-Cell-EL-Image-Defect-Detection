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

Uses the OpenAI Chat Completions API (openai >= 1.x / 2.x compatible):
  client.chat.completions.create(model=..., messages=[...])
  response.choices[0].message.content
"""

from __future__ import annotations

import base64
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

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


def get_client():
    """Create an OpenAI client using OPENAI_API_KEY from the environment.

    Raises OSError with a clear message if the key is missing or is still
    the placeholder value from .env.example.
    """
    import openai  # noqa: PLC0415

    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    _PLACEHOLDER = "sk-..."

    if not api_key or api_key == _PLACEHOLDER or api_key.startswith("sk-..."):
        raise OSError(
            "OPENAI_API_KEY is not configured. "
            "Open .env and replace the placeholder with your real OpenAI key. "
            "Keys look like: sk-proj-... or sk-..."
        )

    return openai.OpenAI(api_key=api_key)


def _fallback_text_answer(message: str, db: Session, exc: Exception) -> str:
    """Return a DB-only summary when the OpenAI call fails."""
    from src.chatbot.memory import build_trend_context  # noqa: PLC0415

    trend = build_trend_context(db)
    if trend.get("total", 0) == 0:
        return (
            "I couldn't reach the AI assistant, and there are no saved inspections yet.\n\n"
            f"Error: {exc}"
        )

    top_classes = trend.get("top_defect_classes") or []
    top_class_text = (
        ", ".join(f"{name} ({count})" for name, count in top_classes[:3])
        if top_classes
        else "n/a"
    )
    return (
        "AI narrative is temporarily unavailable — here is a database-only summary.\n\n"
        f"Question: {message}\n"
        f"Total inspections : {trend.get('total', 0)}\n"
        f"PASS / FAIL       : {trend.get('passed', 0)} / {trend.get('failed', 0)}\n"
        f"Pass rate         : {trend.get('pass_rate', 'n/a')}\n"
        f"Average severity  : {trend.get('avg_severity', 0)}/100\n"
        f"Top defect classes: {top_class_text}\n\n"
        f"_(OpenAI error: {exc})_"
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

    Returns the pipeline result dict extended with:
        answer          str   — model's plain-language response
        inspection_id   int   — DB primary key of the saved Inspection row
    """
    from src.db import crud  # noqa: PLC0415
    from src.inference.pipeline import get_default_pipeline  # noqa: PLC0415

    if pipeline is None:
        pipeline = get_default_pipeline()

    # 1. Run ML inspection pipeline
    result = pipeline.run(image_bytes, filename)

    # 2. Persist inspection row (answer filled in after API call)
    inspection = crud.create_inspection(db, filename, "chatbot", result, question)

    # 3. Build vision message for Chat Completions API
    b64 = base64.standard_b64encode(image_bytes).decode()
    data_uri = f"data:image/jpeg;base64,{b64}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": data_uri, "detail": "auto"},
                },
                {
                    "type": "text",
                    "text": (
                        f"Inspection results:\n{_format_result(result)}"
                        f"\n\nQuestion: {question or 'Analyse this solar cell image.'}"
                    ),
                },
            ],
        },
    ]

    try:
        response = get_client().chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=MAX_TOKENS,
        )
        answer: str = response.choices[0].message.content or ""
    except Exception as exc:
        conf = result.get("top_confidence") or 0.0
        answer = (
            f"Inspection complete.\n\n"
            f"- Verdict: **{result.get('pass_fail', 'N/A')}**\n"
            f"- Top class: {result.get('top_class', 'n/a')} ({conf:.0%})\n"
            f"- Severity: {result.get('severity_score', 0):.0f}/100\n"
            f"- Detections: {len(result.get('detections', []))}\n\n"
            f"_(AI narrative unavailable. Error: {exc})_"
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
    lets gpt-4o-mini answer the user's question with optional tool calls.
    Both turns are saved to the chat_messages table.
    """
    from src.chatbot.memory import build_history_context  # noqa: PLC0415
    from src.chatbot.tools import INSPECTION_TOOLS, dispatch_tool_call  # noqa: PLC0415
    from src.db import crud  # noqa: PLC0415

    context = build_history_context(db)
    user_text = f"{context}\n\nQuestion: {message}"

    messages: list = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]

    try:
        client = get_client()

        # First pass — may include tool calls
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=INSPECTION_TOOLS,
            tool_choice="auto",
            max_tokens=MAX_TOKENS,
        )

        assistant_msg = response.choices[0].message
        answer = assistant_msg.content or ""

        if assistant_msg.tool_calls:
            # Append the assistant's tool-call turn verbatim
            messages.append(assistant_msg)

            # Execute each tool and append its result
            for tc in assistant_msg.tool_calls:
                tool_result = dispatch_tool_call(tc.function.name, tc.function.arguments, db)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_result,
                })

            # Second pass — model synthesises tool results into a final answer
            follow_up = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=MAX_TOKENS,
            )
            answer = follow_up.choices[0].message.content or answer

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
    if analysis.get("contour_count", 0):
        lines.append(f"Contours    : {analysis['contour_count']} measured region(s)")
    return "\n".join(lines)
