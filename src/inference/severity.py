"""
Severity scoring utilities for the dual-model EL inspection pipeline.

The score combines:
  - detection evidence (more severe labels and higher confidence increase risk)
  - classification evidence (top predicted class contributes secondary signal)

All public helpers return plain Python dict/float values so they can be reused by
the pipeline, reports, tests, and future analytics code without importing torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Scores reflect the typical impact of each defect on power output / reliability.
CLASS_SEVERITY_WEIGHTS: dict[str, float] = {
    "short_circuit": 10.0,
    "crack": 9.0,
    "star_crack": 9.0,
    "black_core": 8.0,
    "corner": 7.0,
    "horizontal_dislocation": 7.0,
    "vertical_dislocation": 7.0,
    "fragment": 6.0,
    "thick_line": 5.0,
    "finger": 4.0,
    "scratch": 3.0,
    "printing_error": 3.0,
}

DEFAULT_UNKNOWN_WEIGHT = 5.0


@dataclass(frozen=True)
class SeverityConfig:
    detection_weight: float = 0.6
    classification_weight: float = 0.4
    detection_scale: float = 10.0
    classification_scale: float = 5.0
    threshold: float = 50.0


def get_class_weight(label: str | None) -> float:
    if not label:
        return DEFAULT_UNKNOWN_WEIGHT
    return CLASS_SEVERITY_WEIGHTS.get(label, DEFAULT_UNKNOWN_WEIGHT)


def compute_severity_components(
    cls_result: dict[str, Any],
    detections: list[dict[str, Any]],
    cfg: SeverityConfig,
) -> dict[str, Any]:
    """Return detailed severity contributions for explainability and reporting."""
    det_raw = sum(get_class_weight(d.get("label")) * float(d.get("conf", 0.0)) * cfg.detection_scale
                  for d in detections)
    det_score = min(100.0, det_raw)

    top_class = cls_result.get("top_class")
    top_conf = float(cls_result.get("top_confidence") or 0.0)
    cls_raw = get_class_weight(top_class) * top_conf * cfg.classification_scale
    cls_score = min(100.0, cls_raw) if top_class is not None else 0.0

    has_det = bool(detections)
    has_cls = top_class is not None

    if has_det and has_cls:
        final_score = (cfg.detection_weight * det_score) + (cfg.classification_weight * cls_score)
        strategy = "blended"
    elif has_det:
        final_score = det_score
        strategy = "detection_only"
    elif has_cls:
        final_score = cls_score
        strategy = "classification_only"
    else:
        final_score = 0.0
        strategy = "no_signal"

    rounded = round(final_score, 1)
    return {
        "score": rounded,
        "pass_fail": "FAIL" if rounded > cfg.threshold else "PASS",
        "strategy": strategy,
        "threshold": cfg.threshold,
        "components": {
            "detection": {
                "raw": round(det_raw, 3),
                "score": round(det_score, 1),
                "count": len(detections),
                "weight": cfg.detection_weight,
            },
            "classification": {
                "raw": round(cls_raw, 3),
                "score": round(cls_score, 1),
                "top_class": top_class,
                "top_confidence": top_conf,
                "weight": cfg.classification_weight,
            },
        },
    }
