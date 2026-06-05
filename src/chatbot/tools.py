"""
OpenAI tool-use definitions for structured DB queries (Chat Completions format).

The model can call these tools when a user asks structured questions that are
better served by a precise DB query than by scanning raw inspection text:

    get_inspections_summary  — aggregate stats (pass rate, avg severity, ...)
    get_inspections_by_class — filter rows by defect class name
    get_inspections_by_date  — filter rows by date range
    get_inspection_detail    — fetch one row by ID

Usage (Chat Completions API):

    from src.chatbot.tools import INSPECTION_TOOLS, dispatch_tool_call

    response = client.chat.completions.create(
        model=MODEL,
        messages=[...],
        tools=INSPECTION_TOOLS,
        tool_choice="auto",
    )
    for tc in response.choices[0].message.tool_calls or []:
        result = dispatch_tool_call(tc.function.name, tc.function.arguments, db)
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

# ── Tool definitions ──────────────────────────────────────────────────────────
# Format: OpenAI Responses API FunctionTool schema (openai >= 2.x)

INSPECTION_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_inspections_summary",
            "description": (
                "Return aggregate statistics over all stored inspections: total count, "
                "pass/fail counts, pass rate, average severity score, and the most "
                "common defect classes. Use this for trend questions like "
                "'how many failures this month?' or 'what is the pass rate?'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": ["string", "null"],
                        "enum": ["chatbot", "dashboard", "all", None],
                        "description": "Filter by inspection source. Pass null for all sources.",
                    },
                },
                "required": ["source"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_inspections_by_class",
            "description": (
                "Return recent inspections whose top defect class matches the given "
                "name. Use this for questions like 'show me all crack defects' or "
                "'how many black_core failures were there?'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "class_name": {
                        "type": "string",
                        "description": (
                            "Defect class name. One of: crack, finger, black_core, "
                            "thick_line, star_crack, corner, fragment, scratch, "
                            "horizontal_dislocation, vertical_dislocation, "
                            "printing_error, short_circuit."
                        ),
                    },
                    "limit": {
                        "type": ["integer", "null"],
                        "description": "Maximum rows to return (default 10, max 50). Pass null for default.",
                    },
                },
                "required": ["class_name", "limit"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_inspections_by_date",
            "description": (
                "Return inspections created within a date range. "
                "Use this for questions like 'show failures from last week' or "
                "'what did I inspect on 2026-06-01?'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "date_from": {
                        "type": "string",
                        "description": "Start date in YYYY-MM-DD format (inclusive).",
                    },
                    "date_to": {
                        "type": ["string", "null"],
                        "description": "End date in YYYY-MM-DD format (inclusive). Pass null to use today.",
                    },
                    "pass_fail": {
                        "type": ["string", "null"],
                        "enum": ["PASS", "FAIL", "all", None],
                        "description": "Filter by verdict. Pass null for all.",
                    },
                    "limit": {
                        "type": ["integer", "null"],
                        "description": "Maximum rows to return (default 20, max 100). Pass null for default.",
                    },
                },
                "required": ["date_from", "date_to", "pass_fail", "limit"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_inspection_detail",
            "description": (
                "Fetch the full record for a single inspection by its database ID. "
                "Use this when the user references a specific inspection, e.g. "
                "'tell me more about inspection 42' or 'what was the verdict for id 7?'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "inspection_id": {
                        "type": "integer",
                        "description": "The numeric ID of the inspection.",
                    },
                },
                "required": ["inspection_id"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
]


# ── Tool dispatch ─────────────────────────────────────────────────────────────

def dispatch_tool_call(name: str, arguments_json: str, db: Session) -> str:
    """Execute the named tool with parsed arguments; return a JSON result string.

    This is called by the API chat route after the model requests a tool call.
    The returned string is fed back to the model as the tool result content.

    Raises:
        ValueError  if ``name`` is not a recognised tool.
    """
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Invalid arguments JSON: {exc}"})

    handlers = {
        "get_inspections_summary":   _handle_summary,
        "get_inspections_by_class":  _handle_by_class,
        "get_inspections_by_date":   _handle_by_date,
        "get_inspection_detail":     _handle_detail,
    }
    handler = handlers.get(name)
    if handler is None:
        raise ValueError(f"Unknown tool: {name!r}")

    result = handler(args, db)
    return json.dumps(result, default=str)


# ── Handler implementations ───────────────────────────────────────────────────

def _handle_summary(args: dict, db: Session) -> dict:
    from src.chatbot.memory import build_trend_context  # noqa: PLC0415

    source_filter = args.get("source") or "all"
    trend = build_trend_context(db)

    if source_filter != "all":
        from src.db import crud  # noqa: PLC0415
        rows = crud.get_inspections(db, limit=200, source=source_filter)
        pass_count = sum(1 for r in rows if r.pass_fail == "PASS")
        severities = [r.severity_score for r in rows if r.severity_score is not None]
        trend = {
            "source_filter": source_filter,
            "total": len(rows),
            "passed": pass_count,
            "failed": len(rows) - pass_count,
            "avg_severity": round(sum(severities) / len(severities), 1) if severities else 0.0,
        }

    return trend


def _handle_by_class(args: dict, db: Session) -> dict:
    from src.chatbot.memory import format_inspection_row  # noqa: PLC0415
    from src.db import crud  # noqa: PLC0415

    class_name = args["class_name"]
    limit = min(int(args.get("limit") or 10), 50)

    all_rows = crud.get_inspections(db, limit=200)
    matched = [r for r in all_rows if r.top_class == class_name][:limit]

    return {
        "class_name": class_name,
        "count": len(matched),
        "inspections": [format_inspection_row(r) for r in matched],
    }


def _handle_by_date(args: dict, db: Session) -> dict:
    import datetime  # noqa: PLC0415

    from src.chatbot.memory import format_inspection_row  # noqa: PLC0415
    from src.db import crud  # noqa: PLC0415

    date_from = datetime.date.fromisoformat(args["date_from"])
    date_to_str = args.get("date_to")
    date_to = datetime.date.fromisoformat(date_to_str) if date_to_str else datetime.date.today()
    pass_fail_filter = args.get("pass_fail") or "all"
    limit = min(int(args.get("limit") or 20), 100)

    pf = None if pass_fail_filter == "all" else pass_fail_filter
    rows = crud.get_inspections(db, limit=200, pass_fail=pf)

    matched = [
        r for r in rows
        if r.created_at and date_from <= r.created_at.date() <= date_to
    ][:limit]

    return {
        "date_from": str(date_from),
        "date_to": str(date_to),
        "pass_fail_filter": pass_fail_filter,
        "count": len(matched),
        "inspections": [format_inspection_row(r) for r in matched],
    }


def _handle_detail(args: dict, db: Session) -> dict:
    from src.db import crud  # noqa: PLC0415

    inspection_id = int(args["inspection_id"])
    row = crud.get_inspection_by_id(db, inspection_id)
    if row is None:
        return {"error": f"Inspection {inspection_id} not found."}

    return {
        "id": row.id,
        "created_at": str(row.created_at),
        "image_filename": row.image_filename,
        "source": row.source,
        "top_class": row.top_class,
        "top_confidence": row.top_confidence,
        "detections": row.detections,
        "severity_score": row.severity_score,
        "pass_fail": row.pass_fail,
        "chatbot_answer": row.chatbot_answer,
        "report_path": row.report_path,
        "user_question": row.user_question,
    }
