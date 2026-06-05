"""
Single-image EL defect inspection pipeline.

Flow per image:
    bytes → decode (OpenCV) → CLAHE → classify → detect → annotate → severity → dict

Usage — module-level convenience (uses configs/app.yaml defaults):
    from src.inference.pipeline import run_inspection
    result = run_inspection(image_bytes, "cell_001.jpg")

Usage — explicit Pipeline instance (recommended for API startup):
    from src.inference.pipeline import Pipeline
    pipeline = Pipeline.from_yaml("configs/app.yaml")
    pipeline.load()          # pre-load both models once at startup
    result = pipeline.run(image_bytes, "cell_001.jpg")

Return dict schema:
    image_path          str   — absolute path to the saved annotated JPEG
    annotated_image_url str   — static URL served by FastAPI (/static/uploads/...)
    top_class           str | None
    top_confidence      float | None   (0–1)
    all_classes         list[dict]     [{class_name, confidence}, ...]
    detections          list[dict]     [{label, bbox, conf}, ...]
                          bbox = [xmin, ymin, xmax, ymax] in original-image pixels
    severity_score      float  (0–100)
    pass_fail           str    "PASS" | "FAIL"
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

from src.data.dataset import CLASSES, IDX_TO_CLASS
from src.inference.severity import SeverityConfig, compute_severity_components

# BGR colour palette — one per class (in CLASSES order)
_CLASS_COLORS: list[tuple[int, int, int]] = [
    (0,   165, 255),   # crack              — orange
    (0,   255,   0),   # finger             — green
    (0,     0, 255),   # black_core         — red
    (255,   0,   0),   # thick_line         — blue
    (0,   255, 255),   # star_crack         — yellow
    (255,   0, 255),   # corner             — magenta
    (128, 128,   0),   # fragment           — olive
    (0,   128, 255),   # scratch            — sky-blue
    (255, 128,   0),   # horizontal_dislo.  — amber
    (128,   0, 255),   # vertical_dislo.    — purple
    (0,   200, 128),   # printing_error     — teal
    (200,  50,  50),   # short_circuit      — dark-red
]


# ── Config dataclass ──────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    # Classifier (set to None to disable)
    classifier_checkpoint: str | None = (
        "outputs/models/classification_baseline_efficientnet_b0.pt"
    )
    classifier_arch: str = "efficientnet_b0"
    classifier_img_size: int = 380

    # Detector (set to None to disable)
    detector_weights: str | None = (
        "outputs/runs/el2021_detection_baseline/weights/best.pt"
    )
    detector_conf: float = 0.25
    detector_iou: float = 0.45
    detector_imgsz: int = 640

    # Runtime
    device: str = "mps"

    # Storage
    uploads_dir: str = "outputs/uploads"

    # Severity
    severity_threshold: float = 50.0
    severity_detection_weight: float = 0.6
    severity_classification_weight: float = 0.4
    severity_detection_scale: float = 10.0
    severity_classification_scale: float = 5.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        with open(path) as f:
            d = yaml.safe_load(f)
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})


# ── Pipeline class ────────────────────────────────────────────────────────────

class Pipeline:
    """Lazy-loading inference pipeline for EL defect inspection.

    Both models are loaded on the first call to ``run()`` (or explicitly via
    ``load()`` at app startup). This avoids import-time GPU allocation and lets
    FastAPI's lifespan context control when models hit memory.
    """

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self._device = torch.device(
            cfg.device if cfg.device != "mps" or torch.backends.mps.is_available()
            else "cpu"
        )
        self._cls_model: Any = None
        self._det_model: Any = None
        Path(cfg.uploads_dir).mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/app.yaml") -> Pipeline:
        return cls(PipelineConfig.from_yaml(path))

    # ── Model loading (called once) ───────────────────────────────────────────

    def load(self) -> None:
        """Pre-load both models. Call once at API startup."""
        self._load_classifier()
        self._load_detector()

    def _load_classifier(self) -> None:
        if self._cls_model is not None:
            return
        ckpt = self.cfg.classifier_checkpoint
        if not ckpt or not Path(ckpt).exists():
            return
        from src.models.classifier import load_classifier  # noqa: PLC0415
        self._cls_model, _ = load_classifier(
            ckpt, self._device, arch=self.cfg.classifier_arch
        )

    def _load_detector(self) -> None:
        if self._det_model is not None:
            return
        weights = self.cfg.detector_weights
        if not weights or not Path(weights).exists():
            return
        from ultralytics import YOLO  # noqa: PLC0415
        self._det_model = YOLO(weights)

    # ── Preprocessing ─────────────────────────────────────────────────────────

    def _decode_and_clahe(self, image_bytes: bytes) -> np.ndarray:
        """Decode bytes → grayscale uint8 (H, W), apply CLAHE."""
        arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("cv2.imdecode returned None — invalid image bytes")
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        return clahe.apply(img)

    # ── Classification ────────────────────────────────────────────────────────

    def _classify(self, gray: np.ndarray) -> dict:
        """Run classifier; return classification sub-dict.

        Pre-processing replicates the notebook training pipeline for the legacy
        b0 checkpoint (torchvision, no Albumentations CLAHE — CLAHE was already
        applied by _decode_and_clahe above). Adjust classifier_img_size in
        configs/app.yaml when a new checkpoint is used.
        """
        if self._cls_model is None:
            self._load_classifier()
        if self._cls_model is None:
            return {"top_class": None, "top_confidence": None, "all_classes": []}

        from PIL import Image as PILImage  # noqa: PLC0415
        from torchvision import transforms  # noqa: PLC0415

        size = self.cfg.classifier_img_size
        pil = PILImage.fromarray(gray, mode="L")
        tf = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.25, 0.25, 0.25]),
        ])
        tensor = tf(pil).unsqueeze(0).to(self._device)

        with torch.no_grad():
            logits = self._cls_model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu()

        top_idx = int(probs.argmax().item())
        all_classes = [
            {"class_name": CLASSES[i], "confidence": round(float(probs[i]), 4)}
            for i in range(len(CLASSES))
        ]
        return {
            "top_class": CLASSES[top_idx],
            "top_confidence": round(float(probs[top_idx]), 4),
            "all_classes": all_classes,
        }

    # ── Detection ─────────────────────────────────────────────────────────────

    def _detect(self, gray: np.ndarray) -> list[dict]:
        """Run YOLO detector on a grayscale image; return normalized detections."""
        if self._det_model is None:
            self._load_detector()
        if self._det_model is None:
            return []

        # Ultralytics accepts grayscale; convert to BGR so it has 3 channels
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        results = self._det_model.predict(
            source=bgr,
            conf=self.cfg.detector_conf,
            iou=self.cfg.detector_iou,
            imgsz=self.cfg.detector_imgsz,
            device=str(self._device),
            agnostic_nms=True,
            verbose=False,
        )
        detections: list[dict] = []
        if not results or results[0].boxes is None:
            return detections

        r = results[0]
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().tolist()
            cls_idx = int(box.cls[0].item())
            label = r.names.get(cls_idx, IDX_TO_CLASS.get(cls_idx, str(cls_idx)))
            detections.append({
                "label": label,
                "bbox": [round(v) for v in xyxy],   # [xmin, ymin, xmax, ymax] ints
                "conf": round(float(box.conf[0].item()), 4),
            })
        return detections

    # ── Severity ──────────────────────────────────────────────────────────────

    def _compute_severity(self, cls_result: dict, detections: list[dict]) -> float:
        """Combine detection and classification evidence into a 0–100 score.

        Detection contributes 60 pts max (sum of class_weight × conf × 10, capped).
        Classification contributes 40 pts max (class_weight × confidence × 5).
        If only one source is available, its contribution is scaled to 0–100.
        """
        return self._compute_severity_details(cls_result, detections)["score"]

    def _severity_config(self) -> SeverityConfig:
        return SeverityConfig(
            detection_weight=self.cfg.severity_detection_weight,
            classification_weight=self.cfg.severity_classification_weight,
            detection_scale=self.cfg.severity_detection_scale,
            classification_scale=self.cfg.severity_classification_scale,
            threshold=self.cfg.severity_threshold,
        )

    def _compute_severity_details(self, cls_result: dict, detections: list[dict]) -> dict:
        return compute_severity_components(cls_result, detections, self._severity_config())

    def _run_analysis(self, gray: np.ndarray, detections: list[dict]) -> dict:
        """Compute contour-based analysis for each detected ROI when available."""
        try:
            from src.analysis.contour_extractor import analyze_detection_contours  # noqa: PLC0415
        except ImportError:
            return {"contour_count": 0, "calibration_note": "analysis module unavailable", "contours": []}

        contours = analyze_detection_contours(gray, detections)
        return {
            "contour_count": len(contours),
            "calibration_note": (
                "Measurements are reported in pixels unless a calibration factor is provided."
            ),
            "contours": contours,
        }

    # ── Annotation ────────────────────────────────────────────────────────────

    def _annotate(
        self, gray: np.ndarray, detections: list[dict], cls_result: dict
    ) -> np.ndarray:
        """Draw bounding boxes and labels on the image; return BGR uint8 array."""
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        h, w = bgr.shape[:2]
        font_scale = max(0.4, w / 1024)
        thickness = max(1, w // 512)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cls_idx = CLASSES.index(det["label"]) if det["label"] in CLASSES else 0
            color = _CLASS_COLORS[cls_idx]
            cv2.rectangle(bgr, (x1, y1), (x2, y2), color, thickness + 1)

            label_txt = f"{det['label']} {det['conf']:.0%}"
            (tw, th), baseline = cv2.getTextSize(
                label_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            # Draw filled rectangle behind text so it's readable on any background
            ty = max(y1 - baseline - 2, th + baseline)
            cv2.rectangle(bgr, (x1, ty - th - baseline), (x1 + tw, ty), color, -1)
            cv2.putText(
                bgr, label_txt, (x1, ty - baseline),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness
            )

        # Overlay top classification in top-left corner when no detections found
        if not detections and cls_result.get("top_class"):
            txt = f"cls: {cls_result['top_class']} {cls_result['top_confidence']:.0%}"
            cv2.putText(
                bgr, txt, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 200, 255), thickness
            )
        return bgr

    # ── Save annotated image ──────────────────────────────────────────────────

    def _save_annotated(self, bgr: np.ndarray, filename: str) -> tuple[str, str]:
        """Write annotated image to uploads_dir; return (file_path, static_url)."""
        save_name = f"{uuid.uuid4().hex}_{Path(filename).name}"
        save_path = Path(self.cfg.uploads_dir) / save_name
        cv2.imwrite(str(save_path), bgr)
        static_url = f"/static/uploads/{save_name}"
        return str(save_path), static_url

    # ── Public entry point ────────────────────────────────────────────────────

    def run(self, image_bytes: bytes, filename: str) -> dict:
        """Run the full inspection pipeline on raw image bytes.

        Returns the standard inspection result dict consumed by the API,
        database layer, chatbot, and report generator.
        """
        gray = self._decode_and_clahe(image_bytes)
        cls_result = self._classify(gray)
        detections = self._detect(gray)
        analysis_summary = self._run_analysis(gray, detections)

        annotated_bgr = self._annotate(gray, detections, cls_result)
        image_path, annotated_image_url = self._save_annotated(annotated_bgr, filename)

        severity_details = self._compute_severity_details(cls_result, detections)

        return {
            "image_path":          image_path,
            "annotated_image_url": annotated_image_url,
            "top_class":           cls_result["top_class"],
            "top_confidence":      cls_result["top_confidence"],
            "all_classes":         cls_result["all_classes"],
            "detections":          detections,
            "analysis_summary":    analysis_summary,
            "severity_score":      severity_details["score"],
            "severity_details":    severity_details,
            "pass_fail":           severity_details["pass_fail"],
        }


# ── Module-level singleton ────────────────────────────────────────────────────

_default_pipeline: Pipeline | None = None


def get_default_pipeline(config_path: str = "configs/app.yaml") -> Pipeline:
    """Return the process-level singleton Pipeline, creating it on first call.

    The API should call ``get_default_pipeline().load()`` inside its lifespan
    context so models are in memory before the first request arrives.
    """
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = Pipeline.from_yaml(config_path)
    return _default_pipeline


def run_inspection(image_bytes: bytes, filename: str) -> dict:
    """Convenience wrapper: inspect a single image using the default pipeline."""
    return get_default_pipeline().run(image_bytes, filename)
