"""
Contour extraction utilities for defect ROIs.

The workflow follows the plan's OpenCV-oriented Phase E approach:
CLAHE-enhanced grayscale -> ROI thresholding -> contour extraction -> simple
shape/size measurements.  Results are intentionally lightweight and serializable.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.analysis.distance_measure import CalibrationConfig, summarize_bbox_measurements


def analyze_detection_contours(
    gray: np.ndarray,
    detections: list[dict],
    calibration: CalibrationConfig | None = None,
) -> list[dict]:
    """Return one contour summary per detection ROI."""
    contour_summaries: list[dict] = []
    calibration = calibration or CalibrationConfig()

    for detection in detections:
        x1, y1, x2, y2 = [int(v) for v in detection.get("bbox", [0, 0, 0, 0])]
        roi = gray[max(0, y1):max(y1, y2), max(0, x1):max(x1, x2)]
        if roi.size == 0:
            continue

        blurred = cv2.GaussianBlur(roi, (5, 5), 0)
        _, thresh = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        largest = max(contours, key=cv2.contourArea)
        area_px = float(cv2.contourArea(largest))
        perimeter_px = float(cv2.arcLength(largest, True))
        rx, ry, rw, rh = cv2.boundingRect(largest)

        contour_summaries.append(
            {
                "label": detection.get("label", "unknown"),
                "bbox": [x1, y1, x2, y2],
                "area_px": round(area_px, 3),
                "perimeter_px": round(perimeter_px, 3),
                "point_count": int(len(largest)),
                "measurements": summarize_bbox_measurements(
                    width_px=float(rw),
                    height_px=float(rh),
                    area_px=area_px,
                    calibration=calibration,
                ),
            }
        )

    return contour_summaries
