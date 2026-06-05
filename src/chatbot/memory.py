"""
History context builder for text-only chatbot turns.

build_history_context(db) fetches recent inspection records and formats them
into a compact prompt block that gpt-4o-mini can read to answer questions like:

    "Show me all failures from last week"
    "What was my worst result this month?"
    "Which defect class appeared most often?"

The context is intentionally terse to stay well within the model's token budget.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from src.db.models import Inspection

# Number of recent inspections fetched for context.
# 20 rows ≈ 400–600 tokens; raise to 50 for richer history at higher cost.
_HISTORY_LIMIT = 20


def build_history_context(db: Session, limit: int = _HISTORY_LIMIT) -> str:
    """Fetch recent inspections and return a formatted context block.

    Returns a non-empty string even when the DB is empty (graceful fallback).
    """
    from src.db import crud  # noqa: PLC0415

    rows = crud.get_recent_inspections(db, limit=limit)
    if not rows:
        return "No past inspections found in the database."

    header = f"Recent inspections (most recent first, up to {limit}):\n"
    lines = [format_inspection_row(r) for r in rows]
    return header + "\n".join(lines)


def format_inspection_row(row: Inspection) -> str:
    """Render one Inspection ORM row as a single-line context string."""
    date_str = row.created_at.strftime("%Y-%m-%d %H:%M") if row.created_at else "unknown"
    cls_str = row.top_class or "n/a"
    conf_str = f"{row.top_confidence:.0%}" if row.top_confidence is not None else "n/a"
    sev_str = str(row.severity_score) if row.severity_score is not None else "n/a"
    det_count = len(row.detections) if row.detections else 0
    return (
        f"- [id={row.id}] {date_str} | {row.image_filename} "
        f"| class={cls_str} ({conf_str}) | detections={det_count} "
        f"| severity={sev_str} | {row.pass_fail or 'n/a'} | source={row.source}"
    )


def build_trend_context(db: Session) -> dict:
    """Return aggregate statistics over all inspections for richer prompting.

    Called by the Phase E tool-use path; also useful for dashboard analytics.
    """
    from collections import Counter  # noqa: PLC0415

    from src.db import crud  # noqa: PLC0415

    # Fetch up to 200 rows for trend analysis
    rows = crud.get_inspections(db, limit=200, offset=0)
    if not rows:
        return {"total": 0, "summary": "No inspections found."}

    total = len(rows)
    pass_count = sum(1 for r in rows if r.pass_fail == "PASS")
    fail_count = total - pass_count
    class_counter: Counter = Counter(r.top_class for r in rows if r.top_class)
    severities = [r.severity_score for r in rows if r.severity_score is not None]
    avg_sev = round(sum(severities) / len(severities), 1) if severities else 0.0

    return {
        "total": total,
        "passed": pass_count,
        "failed": fail_count,
        "pass_rate": f"{pass_count / total:.1%}",
        "avg_severity": avg_sev,
        "top_defect_classes": class_counter.most_common(5),
        "summary": (
            f"{total} inspections: {pass_count} PASS / {fail_count} FAIL "
            f"({pass_count / total:.0%} pass rate). "
            f"Avg severity {avg_sev}/100. "
            f"Most common defect: {class_counter.most_common(1)[0][0] if class_counter else 'n/a'}."
        ),
    }
