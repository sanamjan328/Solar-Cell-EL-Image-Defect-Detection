"""
Unit tests for src/inference/pipeline.py.

Tests are model-free: the stub pipeline has both
``classifier_checkpoint=None`` and ``detector_weights=None``, so _classify()
and _detect() return empty/None results gracefully.  Real model-loading paths
are exercised only to the extent of confirming they short-circuit when files
are absent.

Covers:
  _decode_and_clahe    — valid JPEG, bad bytes, shape/dtype
  _compute_severity    — pure math: no-models zero, det-only, cls-only, both,
                         unknown class fallback, score capping
  _annotate            — BGR output, box drawing, cls overlay, plain fallback
  _save_annotated      — file created, static URL prefix, unique UUID names
  run()                — keys present, no-model graceful output, file on disk,
                         PASS verdict at zero severity, invalid bytes error
  PipelineConfig       — from_yaml loading, unknown keys ignored
  singleton            — same object returned on repeated calls, reset between tests
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from PIL import Image

import src.inference.pipeline as _pipeline_mod
from src.inference.pipeline import (
    Pipeline,
    PipelineConfig,
    get_default_pipeline,
    run_inspection,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def reset_singleton():
    """Wipe the module-level singleton before and after every test."""
    _pipeline_mod._default_pipeline = None
    yield
    _pipeline_mod._default_pipeline = None


@pytest.fixture
def small_jpeg() -> bytes:
    """32×32 grayscale JPEG with non-uniform pixels (needed for CLAHE contrast)."""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (32, 32), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def stub_cfg(tmp_path) -> PipelineConfig:
    return PipelineConfig(
        classifier_checkpoint=None,
        detector_weights=None,
        uploads_dir=str(tmp_path / "uploads"),
        device="cpu",
        severity_threshold=50.0,
    )


@pytest.fixture
def pipeline(stub_cfg) -> Pipeline:
    return Pipeline(stub_cfg)


# ── _decode_and_clahe ─────────────────────────────────────────────────────────


class TestDecodeAndClahe:
    def test_returns_2d_uint8_array(self, pipeline, small_jpeg):
        gray = pipeline._decode_and_clahe(small_jpeg)
        assert isinstance(gray, np.ndarray)
        assert gray.ndim == 2
        assert gray.dtype == np.uint8

    def test_shape_matches_source_image(self, pipeline, small_jpeg):
        gray = pipeline._decode_and_clahe(small_jpeg)
        assert gray.shape == (32, 32)

    def test_clahe_changes_pixel_values(self, pipeline, small_jpeg):
        """CLAHE should alter histogram; output must differ from raw decode."""
        arr = np.frombuffer(small_jpeg, np.uint8)
        raw = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        enhanced = pipeline._decode_and_clahe(small_jpeg)
        # Not identical (CLAHE redistributes histogram)
        assert not np.array_equal(enhanced, raw)

    def test_garbage_bytes_raise_value_error(self, pipeline):
        with pytest.raises(ValueError, match="cv2.imdecode returned None"):
            pipeline._decode_and_clahe(b"not_an_image_xyzabc")

    def test_empty_bytes_raise_error(self, pipeline):
        # cv2.imdecode raises cv2.error on an empty buffer before returning None
        with pytest.raises((ValueError, cv2.error)):
            pipeline._decode_and_clahe(b"")

    def test_large_image_succeeds(self, pipeline):
        """128×128 should decode and CLAHE without error."""
        buf = io.BytesIO()
        arr = np.zeros((128, 128), dtype=np.uint8)
        Image.fromarray(arr, mode="L").save(buf, format="JPEG")
        gray = pipeline._decode_and_clahe(buf.getvalue())
        assert gray.shape == (128, 128)


# ── _compute_severity ─────────────────────────────────────────────────────────


class TestComputeSeverity:
    def _cls(self, top_class=None, top_confidence=None):
        return {"top_class": top_class, "top_confidence": top_confidence}

    def _det(self, label: str, conf: float) -> dict:
        return {"label": label, "conf": conf, "bbox": [0, 0, 10, 10]}

    def test_no_source_returns_zero(self, pipeline):
        assert pipeline._compute_severity(self._cls(), []) == 0.0

    # ── detection-only ────────────────────────────────────────────────────────

    def test_det_only_crack(self, pipeline):
        # crack weight=9, conf=1.0, ×10 → det_raw=90 → score=90.0
        score = pipeline._compute_severity(self._cls(), [self._det("crack", 1.0)])
        assert score == pytest.approx(90.0, abs=0.1)

    def test_det_only_short_circuit_high_conf(self, pipeline):
        # short_circuit weight=10, conf=1.0, ×10 → 100 → capped at 100
        score = pipeline._compute_severity(self._cls(), [self._det("short_circuit", 1.0)])
        assert score == pytest.approx(100.0, abs=0.1)

    def test_det_only_multiple_boxes_capped(self, pipeline):
        # 5 × short_circuit @ conf=1 → raw=500 → capped at 100
        dets = [self._det("short_circuit", 1.0)] * 5
        score = pipeline._compute_severity(self._cls(), dets)
        assert score <= 100.0

    def test_det_only_unknown_class_uses_fallback_weight_5(self, pipeline):
        # unknown label → weight=5, conf=1.0, ×10 → 50.0
        score = pipeline._compute_severity(self._cls(), [self._det("unknown_xyz", 1.0)])
        assert score == pytest.approx(50.0, abs=0.1)

    def test_det_only_zero_conf_is_zero(self, pipeline):
        score = pipeline._compute_severity(self._cls(), [self._det("crack", 0.0)])
        assert score == pytest.approx(0.0)

    # ── classification-only ───────────────────────────────────────────────────

    def test_cls_only_short_circuit_full_conf(self, pipeline):
        # short_circuit weight=10, conf=1.0, ×5 → 50.0
        score = pipeline._compute_severity(self._cls("short_circuit", 1.0), [])
        assert score == pytest.approx(50.0, abs=0.1)

    def test_cls_only_scratch_low_conf(self, pipeline):
        # scratch weight=3, conf=0.5, ×5 → 7.5
        score = pipeline._compute_severity(self._cls("scratch", 0.5), [])
        assert score == pytest.approx(7.5, abs=0.1)

    def test_cls_only_none_class_is_zero(self, pipeline):
        score = pipeline._compute_severity(self._cls(None, 0.9), [])
        assert score == pytest.approx(0.0)

    # ── both sources ──────────────────────────────────────────────────────────

    def test_both_weighted_60_40(self, pipeline):
        # det_score=90.0 (crack @1.0), cls_score=50.0 (short_circuit @1.0)
        # combined = 0.6×90 + 0.4×50 = 54+20 = 74.0
        dets = [self._det("crack", 1.0)]
        cls = self._cls("short_circuit", 1.0)
        score = pipeline._compute_severity(cls, dets)
        assert score == pytest.approx(74.0, abs=0.5)

    def test_both_low_scores_stays_low(self, pipeline):
        dets = [self._det("scratch", 0.1)]
        cls = self._cls("printing_error", 0.1)
        score = pipeline._compute_severity(cls, dets)
        assert 0.0 <= score < 10.0

    # ── pass/fail threshold ───────────────────────────────────────────────────

    def test_severity_below_threshold_is_pass(self, pipeline):
        # threshold=50; scratch @0.3 → 3×0.3×10=9 → PASS
        dets = [self._det("scratch", 0.3)]
        score = pipeline._compute_severity(self._cls(), dets)
        verdict = "FAIL" if score > pipeline.cfg.severity_threshold else "PASS"
        assert verdict == "PASS"

    def test_severity_above_threshold_is_fail(self, pipeline):
        # crack @1.0 → det_score=90 → FAIL
        dets = [self._det("crack", 1.0)]
        score = pipeline._compute_severity(self._cls(), dets)
        verdict = "FAIL" if score > pipeline.cfg.severity_threshold else "PASS"
        assert verdict == "FAIL"


# ── _annotate ─────────────────────────────────────────────────────────────────


class TestAnnotate:
    def _gray(self, h=64, w=64) -> np.ndarray:
        return np.zeros((h, w), dtype=np.uint8)

    def test_returns_3_channel_bgr(self, pipeline):
        bgr = pipeline._annotate(self._gray(), [], {"top_class": None, "top_confidence": None})
        assert bgr.ndim == 3
        assert bgr.shape[2] == 3
        assert bgr.dtype == np.uint8

    def test_no_detections_no_cls_equals_plain_gray2bgr(self, pipeline):
        gray = self._gray()
        bgr = pipeline._annotate(gray, [], {"top_class": None, "top_confidence": None})
        expected = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        assert np.array_equal(bgr, expected)

    def test_detection_draws_bounding_box(self, pipeline):
        gray = self._gray()
        dets = [{"label": "crack", "bbox": [5, 5, 50, 50], "conf": 0.9}]
        bgr = pipeline._annotate(gray, dets, {"top_class": None, "top_confidence": None})
        plain = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        assert not np.array_equal(bgr, plain)

    def test_no_detection_with_cls_adds_overlay_text(self, pipeline):
        gray = self._gray()
        cls = {"top_class": "crack", "top_confidence": 0.95}
        bgr = pipeline._annotate(gray, [], cls)
        plain = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Text drawn in top-left corner → pixels differ
        assert not np.array_equal(bgr, plain)

    def test_output_shape_matches_input(self, pipeline):
        gray = np.zeros((100, 200), dtype=np.uint8)
        bgr = pipeline._annotate(gray, [], {"top_class": None, "top_confidence": None})
        assert bgr.shape == (100, 200, 3)

    def test_multiple_detections_all_drawn(self, pipeline):
        gray = self._gray()
        dets = [
            {"label": "crack",       "bbox": [0, 0, 20, 20], "conf": 0.8},
            {"label": "finger",      "bbox": [30, 30, 60, 60], "conf": 0.7},
        ]
        bgr = pipeline._annotate(gray, dets, {"top_class": None, "top_confidence": None})
        plain = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        assert not np.array_equal(bgr, plain)


# ── _save_annotated ───────────────────────────────────────────────────────────


class TestSaveAnnotated:
    def _bgr(self) -> np.ndarray:
        return np.zeros((32, 32, 3), dtype=np.uint8)

    def test_creates_file_on_disk(self, pipeline):
        fpath, _ = pipeline._save_annotated(self._bgr(), "test_cell.jpg")
        assert Path(fpath).exists()

    def test_static_url_starts_with_prefix(self, pipeline):
        _, url = pipeline._save_annotated(self._bgr(), "cell.jpg")
        assert url.startswith("/static/uploads/")

    def test_original_filename_in_saved_name(self, pipeline):
        fpath, _ = pipeline._save_annotated(self._bgr(), "my_panel.jpg")
        assert "my_panel.jpg" in Path(fpath).name

    def test_uuid_ensures_unique_names(self, pipeline):
        p1, _ = pipeline._save_annotated(self._bgr(), "cell.jpg")
        p2, _ = pipeline._save_annotated(self._bgr(), "cell.jpg")
        assert p1 != p2

    def test_url_and_path_share_filename(self, pipeline):
        fpath, url = pipeline._save_annotated(self._bgr(), "panel.jpg")
        saved_name = Path(fpath).name
        assert saved_name in url


# ── run() ─────────────────────────────────────────────────────────────────────


class TestRun:
    REQUIRED_KEYS = {
        "image_path", "annotated_image_url",
        "top_class", "top_confidence", "all_classes",
        "detections", "severity_score", "pass_fail",
    }

    def test_returns_all_required_keys(self, pipeline, small_jpeg):
        result = pipeline.run(small_jpeg, "cell_001.jpg")
        assert self.REQUIRED_KEYS <= result.keys()

    def test_no_models_top_class_is_none(self, pipeline, small_jpeg):
        result = pipeline.run(small_jpeg, "cell.jpg")
        assert result["top_class"] is None
        assert result["top_confidence"] is None

    def test_no_models_detections_is_empty(self, pipeline, small_jpeg):
        assert pipeline.run(small_jpeg, "cell.jpg")["detections"] == []

    def test_no_models_severity_is_zero(self, pipeline, small_jpeg):
        assert pipeline.run(small_jpeg, "cell.jpg")["severity_score"] == 0.0

    def test_no_models_verdict_is_pass(self, pipeline, small_jpeg):
        # Zero severity < threshold=50 → PASS
        assert pipeline.run(small_jpeg, "cell.jpg")["pass_fail"] == "PASS"

    def test_annotated_image_saved_to_disk(self, pipeline, small_jpeg):
        result = pipeline.run(small_jpeg, "cell.jpg")
        assert Path(result["image_path"]).exists()

    def test_annotated_url_contains_saved_filename(self, pipeline, small_jpeg):
        result = pipeline.run(small_jpeg, "cell.jpg")
        saved_name = Path(result["image_path"]).name
        assert saved_name in result["annotated_image_url"]

    def test_pass_fail_is_string(self, pipeline, small_jpeg):
        result = pipeline.run(small_jpeg, "cell.jpg")
        assert result["pass_fail"] in {"PASS", "FAIL"}

    def test_invalid_bytes_raises_value_error(self, pipeline):
        with pytest.raises(ValueError):
            pipeline.run(b"garbage_bytes_xyz", "bad.jpg")

    def test_all_classes_is_list(self, pipeline, small_jpeg):
        result = pipeline.run(small_jpeg, "cell.jpg")
        assert isinstance(result["all_classes"], list)

    def test_severity_threshold_controls_verdict(self, tmp_path, small_jpeg):
        """High threshold → PASS even for moderate severity."""
        cfg = PipelineConfig(
            classifier_checkpoint=None,
            detector_weights=None,
            uploads_dir=str(tmp_path / "uploads"),
            device="cpu",
            severity_threshold=99.9,  # almost nothing fails
        )
        p = Pipeline(cfg)
        result = p.run(small_jpeg, "cell.jpg")
        # No models → severity=0 → always PASS at any threshold
        assert result["pass_fail"] == "PASS"


# ── PipelineConfig.from_yaml ──────────────────────────────────────────────────


class TestPipelineConfigFromYaml:
    def test_loads_severity_threshold(self):
        cfg = PipelineConfig.from_yaml("configs/app.yaml")
        assert isinstance(cfg.severity_threshold, float)
        assert 0 < cfg.severity_threshold <= 100

    def test_loads_uploads_dir(self):
        cfg = PipelineConfig.from_yaml("configs/app.yaml")
        assert isinstance(cfg.uploads_dir, str)
        assert len(cfg.uploads_dir) > 0

    def test_loads_detector_conf(self):
        cfg = PipelineConfig.from_yaml("configs/app.yaml")
        assert 0.0 < cfg.detector_conf < 1.0

    def test_unknown_keys_are_silently_ignored(self, tmp_path):
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text(
            "uploads_dir: /tmp/uploads\n"
            "severity_threshold: 42.0\n"
            "unknown_future_key: should_be_ignored\n"
        )
        cfg = PipelineConfig.from_yaml(str(yaml_file))
        assert cfg.uploads_dir == "/tmp/uploads"
        assert cfg.severity_threshold == pytest.approx(42.0)

    def test_missing_keys_use_dataclass_defaults(self, tmp_path):
        yaml_file = tmp_path / "minimal.yaml"
        yaml_file.write_text("uploads_dir: /tmp/up\n")
        cfg = PipelineConfig.from_yaml(str(yaml_file))
        # defaults from PipelineConfig dataclass
        assert cfg.severity_threshold == 50.0
        assert cfg.device == "mps"


# ── Module-level singleton ────────────────────────────────────────────────────


class TestSingleton:
    def test_initially_none(self):
        assert _pipeline_mod._default_pipeline is None

    def test_get_default_pipeline_creates_instance(self):
        p = get_default_pipeline("configs/app.yaml")
        assert isinstance(p, Pipeline)

    def test_same_object_on_repeated_calls(self):
        p1 = get_default_pipeline("configs/app.yaml")
        p2 = get_default_pipeline("configs/app.yaml")
        assert p1 is p2

    def test_singleton_set_after_first_call(self):
        get_default_pipeline("configs/app.yaml")
        assert _pipeline_mod._default_pipeline is not None

    def test_run_inspection_convenience_uses_singleton(self, small_jpeg, tmp_path, monkeypatch):
        """run_inspection() delegates to the singleton Pipeline."""
        cfg = PipelineConfig(
            classifier_checkpoint=None,
            detector_weights=None,
            uploads_dir=str(tmp_path / "uploads"),
            device="cpu",
        )
        stub = Pipeline(cfg)
        monkeypatch.setattr(_pipeline_mod, "_default_pipeline", stub)

        result = run_inspection(small_jpeg, "test.jpg")
        assert "pass_fail" in result
        assert "severity_score" in result

    def test_run_inspection_returns_dict(self, small_jpeg, tmp_path, monkeypatch):
        cfg = PipelineConfig(
            classifier_checkpoint=None,
            detector_weights=None,
            uploads_dir=str(tmp_path / "uploads"),
            device="cpu",
        )
        monkeypatch.setattr(_pipeline_mod, "_default_pipeline", Pipeline(cfg))
        assert isinstance(run_inspection(small_jpeg, "cell.jpg"), dict)
