"""
Measurement helpers for contour-based EL defect analysis.

The project does not yet persist a calibration factor, so the default output is
pixel-based.  A pixel-to-mm ratio can be supplied later without changing the
calling code.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CalibrationConfig:
    pixels_per_mm: float | None = None

    @property
    def calibrated(self) -> bool:
        return self.pixels_per_mm is not None and self.pixels_per_mm > 0


def to_length_measurement(name: str, pixels: float, calibration: CalibrationConfig) -> dict:
    if calibration.calibrated:
        return {
            "metric": name,
            "value": round(pixels / calibration.pixels_per_mm, 3),
            "unit": "mm",
            "calibrated": True,
        }
    return {
        "metric": name,
        "value": round(pixels, 3),
        "unit": "px",
        "calibrated": False,
    }


def summarize_bbox_measurements(
    width_px: float,
    height_px: float,
    area_px: float,
    calibration: CalibrationConfig | None = None,
) -> list[dict]:
    calibration = calibration or CalibrationConfig()
    measurements = [
        to_length_measurement("width", width_px, calibration),
        to_length_measurement("height", height_px, calibration),
    ]

    if calibration.calibrated:
        area = round(area_px / (calibration.pixels_per_mm ** 2), 3)
        measurements.append(
            {"metric": "area", "value": area, "unit": "mm2", "calibrated": True}
        )
    else:
        measurements.append(
            {"metric": "area", "value": round(area_px, 3), "unit": "px2", "calibrated": False}
        )

    return measurements
