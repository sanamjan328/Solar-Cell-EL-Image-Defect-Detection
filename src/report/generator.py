"""
HTML report generator for solar EL inspections.

Reports are rendered with Jinja2 so the route can stay thin and future PDF
export can reuse the same HTML body.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

TEMPLATES_DIR = Path(__file__).with_name("templates")

_env = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
)


def render_inspection_report(row: Any) -> str:
    template = _env.get_template("inspection_report.html")
    analysis = row.analysis_summary or {}
    return template.render(
        inspection=row,
        detections=row.detections or [],
        all_classes=row.all_classes or [],
        contours=analysis.get("contours", []),
        contour_count=analysis.get("contour_count", 0),
        calibration_note=analysis.get("calibration_note"),
        severity_details=_build_severity_details(row),
    )


def _build_severity_details(row: Any) -> dict[str, Any]:
    severity = row.severity_score or 0.0
    if severity > 70:
        tone = "critical"
    elif severity > 40:
        tone = "warning"
    else:
        tone = "stable"

    return {
        "score": severity,
        "tone": tone,
        "verdict": row.pass_fail or "n/a",
    }
