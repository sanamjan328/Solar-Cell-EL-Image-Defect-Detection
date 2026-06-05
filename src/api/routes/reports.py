"""
GET /api/reports/{inspection_id}  — serve or generate an HTML inspection report.

Phase C/D: generates a self-contained HTML report inline.
Phase E upgrade: replace _generate_html() with the full Jinja2 generator from
                 src/report/generator.py once that module is built.
"""

from __future__ import annotations

import html
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy.orm import Session

from src.db import crud
from src.db.session import get_db

router = APIRouter(tags=["reports"])

_REPORTS_DIR = Path("outputs/reports")
_REPORTS_DIR.mkdir(parents=True, exist_ok=True)


@router.get(
    "/api/reports/{inspection_id}",
    response_class=HTMLResponse,
    response_model=None,
    summary="Get or generate an HTML inspection report",
)
def get_report(
    inspection_id: int,
    db: Session = Depends(get_db),
):
    """Return the HTML inspection report for a given inspection ID.

    If a report has already been generated and saved to ``outputs/reports/``,
    that file is returned directly (no regeneration).  Otherwise a new report
    is generated, saved to disk, and the DB row is updated with the path.

    Phase E: swap ``_generate_html()`` for the full Jinja2 template.
    """
    row = crud.get_inspection_by_id(db, inspection_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Inspection {inspection_id} not found.")

    # Return cached file if it exists
    if row.report_path:
        cached = Path(row.report_path)
        if cached.exists():
            return FileResponse(str(cached), media_type="text/html")

    # Generate, save, update DB
    report_html = _generate_html(row)
    report_path = _REPORTS_DIR / f"{inspection_id}.html"
    report_path.write_text(report_html, encoding="utf-8")
    crud.update_inspection_report(db, inspection_id, str(report_path))

    return HTMLResponse(content=report_html)


# ── HTML generation (Phase C/D placeholder) ───────────────────────────────────

def _generate_html(row) -> str:  # type: ignore[return]
    """Generate a self-contained HTML report from an Inspection ORM row.

    Replace this function body with a call to src.report.generator once
    the Jinja2 template is ready (Phase E).
    """
    e = html.escape  # shorthand

    detections = row.detections or []
    all_classes = row.all_classes or []
    det_rows = "".join(
        f"<tr><td>{e(d.get('label',''))}</td>"
        f"<td>{d.get('conf', 0):.1%}</td>"
        f"<td>{d.get('bbox', [])}</td></tr>"
        for d in detections
    )
    cls_rows = "".join(
        f"<tr><td>{e(c.get('class_name',''))}</td>"
        f"<td>{c.get('confidence', 0):.1%}</td></tr>"
        for c in all_classes
    )

    verdict_color = "#c0392b" if row.pass_fail == "FAIL" else "#27ae60"
    sev = row.severity_score or 0.0
    sev_color = "#c0392b" if sev > 70 else "#e67e22" if sev > 40 else "#27ae60"

    annotated_html = ""
    if row.annotated_image_url:
        annotated_html = (
            f'<img src="{e(row.annotated_image_url)}" '
            f'style="max-width:600px;border:1px solid #ccc;border-radius:4px;" '
            f'alt="Annotated image" />'
        )

    chatbot_section = ""
    if row.chatbot_answer:
        chatbot_section = f"""
        <section>
          <h2>AI Analysis</h2>
          <blockquote style="border-left:4px solid #3498db;padding:8px 16px;margin:0;
                             background:#f0f7ff;border-radius:0 4px 4px 0;">
            {e(row.chatbot_answer).replace(chr(10), "<br>")}
          </blockquote>
        </section>"""

    created = row.created_at.strftime("%Y-%m-%d %H:%M UTC") if row.created_at else "n/a"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Inspection Report #{row.id}</title>
  <style>
    body {{font-family:system-ui,sans-serif;max-width:900px;margin:40px auto;
           padding:0 20px;color:#222;line-height:1.6;}}
    h1 {{color:#2c3e50;border-bottom:2px solid #3498db;padding-bottom:8px;}}
    h2 {{color:#34495e;margin-top:32px;}}
    table {{border-collapse:collapse;width:100%;margin-top:8px;}}
    th,td {{border:1px solid #ddd;padding:8px 12px;text-align:left;}}
    th {{background:#f2f2f2;font-weight:600;}}
    .badge {{display:inline-block;padding:4px 12px;border-radius:12px;
             font-weight:700;color:#fff;font-size:0.9em;}}
    .meta td:first-child {{font-weight:600;width:200px;color:#555;}}
    section {{margin-top:32px;}}
  </style>
</head>
<body>
  <h1>EL Cell Inspection Report — #{row.id}</h1>

  <section>
    <table class="meta">
      <tr><td>Inspection ID</td><td>{row.id}</td></tr>
      <tr><td>Date</td><td>{created}</td></tr>
      <tr><td>Image</td><td>{e(row.image_filename)}</td></tr>
      <tr><td>Source</td><td>{e(row.source)}</td></tr>
      <tr><td>Top Defect Class</td>
          <td>{e(row.top_class or "n/a")}
            {"(" + f"{row.top_confidence:.1%}" + ")" if row.top_confidence else ""}
          </td></tr>
      <tr><td>Verdict</td>
          <td><span class="badge" style="background:{verdict_color};">
            {e(row.pass_fail or "n/a")}
          </span></td></tr>
      <tr><td>Severity Score</td>
          <td><span style="font-weight:700;color:{sev_color};">{sev:.1f}</span> / 100</td></tr>
    </table>
  </section>

  {f'<section><h2>Annotated Image</h2>{annotated_html}</section>'
   if annotated_html else ''}

  <section>
    <h2>Detections ({len(detections)})</h2>
    {'<p style="color:#888;">No detections.</p>'
     if not detections else
     f'<table><thead><tr><th>Class</th><th>Confidence</th><th>Bounding Box</th></tr></thead>'
     f'<tbody>{det_rows}</tbody></table>'}
  </section>

  <section>
    <h2>Full Classification Scores</h2>
    {'<p style="color:#888;">Not available.</p>'
     if not all_classes else
     f'<table><thead><tr><th>Class</th><th>Confidence</th></tr></thead>'
     f'<tbody>{cls_rows}</tbody></table>'}
  </section>

  {chatbot_section}

  <footer style="margin-top:48px;font-size:0.8em;color:#aaa;border-top:1px solid #eee;
                 padding-top:12px;">
    Generated by Solar EL Defect Inspector
  </footer>
</body>
</html>"""
