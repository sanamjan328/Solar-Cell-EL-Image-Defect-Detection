"""
Unit tests for src/db/crud.py.

Every test uses the ``db_session`` fixture (in-memory SQLite) from conftest.py.
No HTTP layer, no ML models — pure database read/write coverage.

Covers:
  create_inspection         — all fields, minimal dict, auto-id sequencing
  update_inspection_answer  — happy path and missing-id no-op
  update_inspection_report  — happy path and missing-id no-op
  get_inspections           — empty DB, pagination, source filter, pass_fail filter
  get_inspection_by_id      — found and not-found
  get_recent_inspections    — ordering, limit, empty DB
  save_chat_message         — roles, linked inspection, image_path
  get_chat_history          — ascending order, limit, empty DB
"""

from __future__ import annotations

import pytest

from src.db import crud
from src.db.models import ChatMessage, Inspection


# ── Shared helpers ────────────────────────────────────────────────────────────


def _result(**overrides) -> dict:
    """Minimal valid pipeline result dict with optional field overrides."""
    base: dict = {
        "image_path": "outputs/uploads/abc_cell.jpg",
        "annotated_image_url": "/static/uploads/abc_cell.jpg",
        "top_class": "crack",
        "top_confidence": 0.87,
        "all_classes": [{"class_name": "crack", "confidence": 0.87}],
        "detections": [{"label": "crack", "bbox": [10, 20, 80, 90], "conf": 0.82}],
        "severity_score": 65.0,
        "pass_fail": "FAIL",
    }
    base.update(overrides)
    return base


def _create(db, filename="cell.jpg", source="dashboard", **kwargs) -> Inspection:
    """Shortcut to create one inspection row."""
    return crud.create_inspection(db, filename, source, _result(**kwargs))


# ── create_inspection ─────────────────────────────────────────────────────────


class TestCreateInspection:
    def test_returns_inspection_with_id(self, db_session):
        row = _create(db_session)
        assert isinstance(row.id, int)
        assert row.id >= 1

    def test_persists_filename(self, db_session):
        row = _create(db_session, filename="solar_001.jpg")
        assert row.image_filename == "solar_001.jpg"

    def test_persists_source(self, db_session):
        row = _create(db_session, source="chatbot")
        assert row.source == "chatbot"

    def test_persists_classification_fields(self, db_session):
        row = _create(db_session, top_class="star_crack", top_confidence=0.72)
        assert row.top_class == "star_crack"
        assert row.top_confidence == pytest.approx(0.72)

    def test_persists_severity_and_verdict(self, db_session):
        row = _create(db_session, severity_score=82.5, pass_fail="FAIL")
        assert row.severity_score == pytest.approx(82.5)
        assert row.pass_fail == "FAIL"

    def test_persists_detections_as_list(self, db_session):
        row = _create(db_session)
        assert isinstance(row.detections, list)
        assert row.detections[0]["label"] == "crack"
        assert row.detections[0]["bbox"] == [10, 20, 80, 90]

    def test_persists_all_classes_json(self, db_session):
        row = _create(db_session)
        assert isinstance(row.all_classes, list)
        assert row.all_classes[0]["class_name"] == "crack"

    def test_stores_annotated_image_url(self, db_session):
        row = _create(db_session)
        assert row.annotated_image_url == "/static/uploads/abc_cell.jpg"

    def test_user_question_stored_when_provided(self, db_session):
        row = crud.create_inspection(
            db_session, "x.jpg", "chatbot", _result(), user_question="Any cracks?"
        )
        assert row.user_question == "Any cracks?"

    def test_user_question_null_by_default(self, db_session):
        row = _create(db_session)
        assert row.user_question is None

    def test_chatbot_answer_null_on_creation(self, db_session):
        row = _create(db_session)
        assert row.chatbot_answer is None

    def test_report_path_null_on_creation(self, db_session):
        row = _create(db_session)
        assert row.report_path is None

    def test_minimal_result_dict_nulls_gracefully(self, db_session):
        """Result dict with only the mandatory path keys — everything else None."""
        minimal = {"image_path": "p.jpg", "annotated_image_url": "/s/p.jpg"}
        row = crud.create_inspection(db_session, "p.jpg", "dashboard", minimal)
        assert row.top_class is None
        assert row.top_confidence is None
        assert row.severity_score is None
        assert row.pass_fail is None
        assert row.detections is None

    def test_ids_are_sequential(self, db_session):
        r1 = _create(db_session)
        r2 = _create(db_session)
        assert r2.id > r1.id

    def test_multiple_rows_are_independent(self, db_session):
        r1 = _create(db_session, filename="a.jpg", top_class="crack")
        r2 = _create(db_session, filename="b.jpg", top_class="finger")
        assert r1.image_filename != r2.image_filename
        assert r1.top_class != r2.top_class


# ── update_inspection_answer ──────────────────────────────────────────────────


class TestUpdateInspectionAnswer:
    def test_sets_chatbot_answer(self, db_session):
        row = _create(db_session, source="chatbot")
        crud.update_inspection_answer(db_session, row.id, "AI analysis: crack detected.")
        db_session.refresh(row)
        assert row.chatbot_answer == "AI analysis: crack detected."

    def test_overwrites_existing_answer(self, db_session):
        row = _create(db_session, source="chatbot")
        crud.update_inspection_answer(db_session, row.id, "First answer.")
        crud.update_inspection_answer(db_session, row.id, "Updated answer.")
        db_session.refresh(row)
        assert row.chatbot_answer == "Updated answer."

    def test_missing_id_is_silent(self, db_session):
        # Must not raise — missing ID is a no-op
        crud.update_inspection_answer(db_session, 99999, "ghost answer")

    def test_does_not_affect_other_rows(self, db_session):
        r1 = _create(db_session)
        r2 = _create(db_session)
        crud.update_inspection_answer(db_session, r1.id, "Only for r1.")
        db_session.refresh(r2)
        assert r2.chatbot_answer is None


# ── update_inspection_report ──────────────────────────────────────────────────


class TestUpdateInspectionReport:
    def test_sets_report_path(self, db_session):
        row = _create(db_session)
        crud.update_inspection_report(db_session, row.id, "outputs/reports/1.html")
        db_session.refresh(row)
        assert row.report_path == "outputs/reports/1.html"

    def test_missing_id_is_silent(self, db_session):
        crud.update_inspection_report(db_session, 99999, "outputs/reports/ghost.html")

    def test_does_not_affect_other_rows(self, db_session):
        r1 = _create(db_session)
        r2 = _create(db_session)
        crud.update_inspection_report(db_session, r1.id, "report_1.html")
        db_session.refresh(r2)
        assert r2.report_path is None


# ── get_inspections ───────────────────────────────────────────────────────────


class TestGetInspections:
    def _seed(self, db, n: int = 3) -> list[Inspection]:
        rows = []
        for i in range(n):
            src = "chatbot" if i % 2 == 0 else "dashboard"
            pf = "FAIL" if i == 0 else "PASS"
            rows.append(_create(db, filename=f"img_{i}.jpg", source=src, pass_fail=pf))
        return rows

    def test_empty_db_returns_empty_list(self, db_session):
        assert crud.get_inspections(db_session) == []

    def test_returns_all_rows(self, db_session):
        self._seed(db_session, 3)
        rows = crud.get_inspections(db_session)
        assert len(rows) == 3

    def test_ordered_most_recent_first(self, db_session):
        self._seed(db_session, 3)
        rows = crud.get_inspections(db_session)
        assert rows[0].id > rows[-1].id

    def test_limit_respected(self, db_session):
        self._seed(db_session, 5)
        assert len(crud.get_inspections(db_session, limit=2)) == 2

    def test_offset_skips_rows(self, db_session):
        self._seed(db_session, 4)
        all_ids = {r.id for r in crud.get_inspections(db_session)}
        page2 = {r.id for r in crud.get_inspections(db_session, limit=2, offset=2)}
        assert page2.issubset(all_ids)
        first_page = {r.id for r in crud.get_inspections(db_session, limit=2, offset=0)}
        assert first_page.isdisjoint(page2)

    def test_filter_source_chatbot(self, db_session):
        self._seed(db_session, 4)
        rows = crud.get_inspections(db_session, source="chatbot")
        assert all(r.source == "chatbot" for r in rows)
        assert len(rows) > 0

    def test_filter_source_dashboard(self, db_session):
        self._seed(db_session, 4)
        rows = crud.get_inspections(db_session, source="dashboard")
        assert all(r.source == "dashboard" for r in rows)

    def test_filter_pass_fail(self, db_session):
        self._seed(db_session, 4)
        fail_rows = crud.get_inspections(db_session, pass_fail="FAIL")
        assert all(r.pass_fail == "FAIL" for r in fail_rows)
        assert len(fail_rows) == 1  # only first seed is FAIL

    def test_filter_pass(self, db_session):
        self._seed(db_session, 4)
        pass_rows = crud.get_inspections(db_session, pass_fail="PASS")
        assert all(r.pass_fail == "PASS" for r in pass_rows)

    def test_combined_filters_source_and_pass_fail(self, db_session):
        self._seed(db_session, 6)
        rows = crud.get_inspections(db_session, source="dashboard", pass_fail="PASS")
        assert all(r.source == "dashboard" and r.pass_fail == "PASS" for r in rows)


# ── get_inspection_by_id ──────────────────────────────────────────────────────


class TestGetInspectionById:
    def test_found_returns_correct_row(self, db_session):
        row = _create(db_session, filename="target.jpg")
        fetched = crud.get_inspection_by_id(db_session, row.id)
        assert fetched is not None
        assert fetched.id == row.id
        assert fetched.image_filename == "target.jpg"

    def test_not_found_returns_none(self, db_session):
        assert crud.get_inspection_by_id(db_session, 999999) is None

    def test_returns_none_on_empty_db(self, db_session):
        assert crud.get_inspection_by_id(db_session, 1) is None

    def test_does_not_return_wrong_row(self, db_session):
        r1 = _create(db_session, filename="first.jpg")
        r2 = _create(db_session, filename="second.jpg")
        fetched = crud.get_inspection_by_id(db_session, r1.id)
        assert fetched.id != r2.id


# ── get_recent_inspections ────────────────────────────────────────────────────


class TestGetRecentInspections:
    def test_empty_db_returns_empty_list(self, db_session):
        assert crud.get_recent_inspections(db_session) == []

    def test_returns_most_recent_first(self, db_session):
        for i in range(5):
            _create(db_session, filename=f"img_{i}.jpg")
        rows = crud.get_recent_inspections(db_session)
        assert rows[0].id > rows[-1].id

    def test_limit_respected(self, db_session):
        for _ in range(10):
            _create(db_session)
        rows = crud.get_recent_inspections(db_session, limit=3)
        assert len(rows) == 3

    def test_default_limit_is_20(self, db_session):
        for _ in range(25):
            _create(db_session)
        rows = crud.get_recent_inspections(db_session)
        assert len(rows) == 20

    def test_returns_all_when_fewer_than_limit(self, db_session):
        for i in range(4):
            _create(db_session, filename=f"img_{i}.jpg")
        rows = crud.get_recent_inspections(db_session, limit=20)
        assert len(rows) == 4


# ── save_chat_message ─────────────────────────────────────────────────────────


class TestSaveChatMessage:
    def test_user_role_persisted(self, db_session):
        msg = crud.save_chat_message(db_session, "user", "Hello!")
        assert msg.id is not None
        assert msg.role == "user"
        assert msg.content == "Hello!"

    def test_assistant_role_persisted(self, db_session):
        msg = crud.save_chat_message(db_session, "assistant", "I see a crack.")
        assert msg.role == "assistant"
        assert msg.content == "I see a crack."

    def test_inspection_id_null_by_default(self, db_session):
        msg = crud.save_chat_message(db_session, "user", "No image question.")
        assert msg.inspection_id is None

    def test_linked_to_inspection(self, db_session):
        row = _create(db_session)
        msg = crud.save_chat_message(db_session, "user", "Question?", inspection_id=row.id)
        assert msg.inspection_id == row.id

    def test_image_path_stored(self, db_session):
        msg = crud.save_chat_message(
            db_session, "user", "Check this.", image_path="outputs/uploads/x.jpg"
        )
        assert msg.image_path == "outputs/uploads/x.jpg"

    def test_image_path_null_by_default(self, db_session):
        msg = crud.save_chat_message(db_session, "assistant", "No image.")
        assert msg.image_path is None

    def test_returns_chat_message_instance(self, db_session):
        msg = crud.save_chat_message(db_session, "user", "hi")
        assert isinstance(msg, ChatMessage)


# ── get_chat_history ──────────────────────────────────────────────────────────


class TestGetChatHistory:
    def test_empty_db_returns_empty_list(self, db_session):
        assert crud.get_chat_history(db_session) == []

    def test_ascending_chronological_order(self, db_session):
        crud.save_chat_message(db_session, "user", "First")
        crud.save_chat_message(db_session, "assistant", "Second")
        crud.save_chat_message(db_session, "user", "Third")
        history = crud.get_chat_history(db_session)
        assert history[0].content == "First"
        assert history[1].content == "Second"
        assert history[2].content == "Third"

    def test_limit_respected(self, db_session):
        for i in range(10):
            crud.save_chat_message(db_session, "user", f"msg {i}")
        history = crud.get_chat_history(db_session, limit=4)
        assert len(history) == 4

    def test_returns_all_up_to_default_limit(self, db_session):
        for i in range(5):
            crud.save_chat_message(db_session, "user", f"msg {i}")
        history = crud.get_chat_history(db_session)
        assert len(history) == 5

    def test_returns_chat_message_instances(self, db_session):
        crud.save_chat_message(db_session, "user", "hello")
        msgs = crud.get_chat_history(db_session)
        assert all(isinstance(m, ChatMessage) for m in msgs)
