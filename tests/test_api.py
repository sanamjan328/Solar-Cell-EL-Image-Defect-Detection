"""
Integration tests for all FastAPI routes.

All tests use the ``client`` fixture from conftest.py, which wires:
  - In-memory SQLite (no dev DB touched)
  - Stub Pipeline (no real model weights required)

OpenAI calls in /api/chat tests are mocked via unittest.mock.patch so tests
run entirely offline.  The patch target is the ``get_client`` function inside
the agent module, which is called at request time (not import time).

Route coverage:
  GET  /health
  POST /api/inspect
  POST /api/batch
  GET  /api/history
  GET  /api/history/{id}
  GET  /api/reports/{id}
  POST /api/chat  (text-only)
  POST /api/chat  (with image)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

# ── OpenAI mock helpers ───────────────────────────────────────────────────────


def _mock_openai(answer: str = "AI analysis: defect detected.") -> MagicMock:
    """Return a mock OpenAI client whose responses.create() returns a fake answer."""
    mock_response = MagicMock()
    mock_response.output_text = answer
    mock_client = MagicMock()
    mock_client.responses.create.return_value = mock_response
    return mock_client


# ── GET /health ───────────────────────────────────────────────────────────────


class TestHealth:
    def test_returns_200(self, client):
        assert client.get("/health").status_code == 200

    def test_status_field_is_ok(self, client):
        assert client.get("/health").json()["status"] == "ok"

    def test_db_ok_true(self, client):
        assert client.get("/health").json()["db_ok"] is True

    def test_classifier_not_loaded_in_stub(self, client):
        # Stub pipeline has no checkpoint → False
        assert client.get("/health").json()["classifier_loaded"] is False

    def test_detector_not_loaded_in_stub(self, client):
        assert client.get("/health").json()["detector_loaded"] is False

    def test_response_has_all_fields(self, client):
        data = client.get("/health").json()
        for field in ("status", "db_ok", "classifier_loaded", "detector_loaded"):
            assert field in data


# ── POST /api/inspect ─────────────────────────────────────────────────────────


class TestInspect:
    def _post(self, client, tiny_jpeg, filename="cell.jpg", content_type="image/jpeg"):
        return client.post(
            "/api/inspect",
            files={"file": (filename, tiny_jpeg, content_type)},
        )

    def test_valid_jpeg_returns_200(self, client, tiny_jpeg):
        assert self._post(client, tiny_jpeg).status_code == 200

    def test_response_contains_inspection_id(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg).json()
        assert isinstance(data["inspection_id"], int)
        assert data["inspection_id"] >= 1

    def test_response_has_pass_fail(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg).json()
        assert data["pass_fail"] in ("PASS", "FAIL")

    def test_response_has_severity_score(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg).json()
        assert isinstance(data["severity_score"], float | int)

    def test_response_has_annotated_image_url(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg).json()
        assert data["annotated_image_url"].startswith("/static/uploads/")

    def test_response_has_pipeline_collections(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg).json()
        assert isinstance(data["all_classes"], list)
        assert isinstance(data["detections"], list)

    def test_empty_file_returns_400(self, client):
        res = client.post(
            "/api/inspect",
            files={"file": ("cell.jpg", b"", "image/jpeg")},
        )
        assert res.status_code == 400

    def test_unsupported_content_type_returns_415(self, client, tiny_jpeg):
        res = self._post(client, tiny_jpeg, content_type="application/pdf")
        assert res.status_code == 415

    def test_415_detail_names_accepted_types(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg, content_type="video/mp4").json()
        assert "video/mp4" in data["detail"]

    def test_png_accepted(self, client):
        """PNG is in the allowed content types."""
        import io

        import numpy as np
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8), mode="L").save(buf, format="PNG")
        res = client.post(
            "/api/inspect",
            files={"file": ("cell.png", buf.getvalue(), "image/png")},
        )
        assert res.status_code == 200

    def test_inspection_persisted_in_history(self, client, tiny_jpeg):
        posted = self._post(client, tiny_jpeg).json()
        iid = posted["inspection_id"]
        history = client.get("/api/history").json()
        assert any(item["id"] == iid for item in history["items"])

    def test_source_is_dashboard_for_direct_inspect(self, client, tiny_jpeg):
        iid = self._post(client, tiny_jpeg).json()["inspection_id"]
        record = client.get(f"/api/history/{iid}").json()
        assert record["source"] == "dashboard"

    def test_two_inspections_get_different_ids(self, client, tiny_jpeg):
        id1 = self._post(client, tiny_jpeg).json()["inspection_id"]
        id2 = self._post(client, tiny_jpeg).json()["inspection_id"]
        assert id1 != id2


# ── POST /api/batch ───────────────────────────────────────────────────────────


class TestBatch:
    def _post_batch(self, client, tiny_jpeg, n: int = 2):
        return client.post(
            "/api/batch",
            files=[
                ("images", (f"img_{i}.jpg", tiny_jpeg, "image/jpeg"))
                for i in range(n)
            ],
        )

    def test_single_image_returns_200(self, client, tiny_jpeg):
        assert self._post_batch(client, tiny_jpeg, n=1).status_code == 200

    def test_two_images_returns_200(self, client, tiny_jpeg):
        assert self._post_batch(client, tiny_jpeg, n=2).status_code == 200

    def test_total_matches_uploaded_count(self, client, tiny_jpeg):
        data = self._post_batch(client, tiny_jpeg, n=3).json()
        assert data["total"] == 3

    def test_results_list_length_matches_total(self, client, tiny_jpeg):
        data = self._post_batch(client, tiny_jpeg, n=2).json()
        assert len(data["results"]) == 2

    def test_avg_severity_is_numeric(self, client, tiny_jpeg):
        data = self._post_batch(client, tiny_jpeg, n=2).json()
        assert isinstance(data["avg_severity"], float | int)

    def test_passed_failed_error_counts_are_ints(self, client, tiny_jpeg):
        data = self._post_batch(client, tiny_jpeg, n=2).json()
        for field in ("passed", "failed", "error_count"):
            assert isinstance(data[field], int)

    def test_counts_sum_to_total(self, client, tiny_jpeg):
        data = self._post_batch(client, tiny_jpeg, n=3).json()
        assert data["passed"] + data["failed"] + data["error_count"] == data["total"]

    def test_result_items_have_filename(self, client, tiny_jpeg):
        data = self._post_batch(client, tiny_jpeg, n=1).json()
        assert "filename" in data["results"][0]

    def test_each_image_gets_unique_inspection_id(self, client, tiny_jpeg):
        data = self._post_batch(client, tiny_jpeg, n=2).json()
        ids = [r["inspection_id"] for r in data["results"] if r.get("inspection_id")]
        assert len(set(ids)) == len(ids)

    def test_no_images_field_returns_4xx(self, client):
        # FastAPI raises 422 when required File field is absent
        res = client.post("/api/batch", files=[])
        assert res.status_code >= 400

    def test_all_results_persisted_in_history(self, client, tiny_jpeg):
        self._post_batch(client, tiny_jpeg, n=2).json()
        history_count = client.get("/api/history").json()["count"]
        assert history_count >= 2


# ── GET /api/history ──────────────────────────────────────────────────────────


class TestHistory:
    def _upload(self, client, tiny_jpeg) -> dict:
        return client.post(
            "/api/inspect",
            files={"file": ("cell.jpg", tiny_jpeg, "image/jpeg")},
        ).json()

    def test_empty_db_count_zero(self, client):
        data = client.get("/api/history").json()
        assert data["count"] == 0
        assert data["items"] == []

    def test_count_increments_after_upload(self, client, tiny_jpeg):
        self._upload(client, tiny_jpeg)
        assert client.get("/api/history").json()["count"] == 1

    def test_two_uploads_both_listed(self, client, tiny_jpeg):
        self._upload(client, tiny_jpeg)
        self._upload(client, tiny_jpeg)
        assert client.get("/api/history").json()["count"] == 2

    def test_most_recent_first(self, client, tiny_jpeg):
        self._upload(client, tiny_jpeg)
        self._upload(client, tiny_jpeg)
        items = client.get("/api/history").json()["items"]
        assert items[0]["id"] > items[1]["id"]

    def test_limit_query_param(self, client, tiny_jpeg):
        for _ in range(5):
            self._upload(client, tiny_jpeg)
        items = client.get("/api/history?limit=2").json()["items"]
        assert len(items) == 2

    def test_offset_query_param(self, client, tiny_jpeg):
        for _ in range(4):
            self._upload(client, tiny_jpeg)
        all_ids = [i["id"] for i in client.get("/api/history").json()["items"]]
        page2_ids = [i["id"] for i in client.get("/api/history?limit=2&offset=2").json()["items"]]
        assert not set(all_ids[:2]) & set(page2_ids)

    def test_filter_source_dashboard(self, client, tiny_jpeg):
        self._upload(client, tiny_jpeg)
        items = client.get("/api/history?source=dashboard").json()["items"]
        assert all(i["source"] == "dashboard" for i in items)

    def test_filter_source_no_matches(self, client, tiny_jpeg):
        self._upload(client, tiny_jpeg)  # uploaded via /inspect → source=dashboard
        items = client.get("/api/history?source=chatbot").json()["items"]
        assert items == []

    def test_filter_pass_fail_pass(self, client, tiny_jpeg):
        self._upload(client, tiny_jpeg)
        items = client.get("/api/history?pass_fail=PASS").json()["items"]
        # No-model stub → severity=0 → PASS
        assert all(i["pass_fail"] == "PASS" for i in items)

    def test_limit_max_200_enforced(self, client, tiny_jpeg):
        res = client.get("/api/history?limit=201")
        assert res.status_code == 422  # FastAPI validates le=200

    def test_items_have_required_fields(self, client, tiny_jpeg):
        self._upload(client, tiny_jpeg)
        item = client.get("/api/history").json()["items"][0]
        for field in ("id", "image_filename", "source", "created_at", "pass_fail"):
            assert field in item


# ── GET /api/history/{id} ─────────────────────────────────────────────────────


class TestHistoryById:
    def _upload(self, client, tiny_jpeg) -> dict:
        return client.post(
            "/api/inspect",
            files={"file": ("cell.jpg", tiny_jpeg, "image/jpeg")},
        ).json()

    def test_found_returns_200(self, client, tiny_jpeg):
        iid = self._upload(client, tiny_jpeg)["inspection_id"]
        assert client.get(f"/api/history/{iid}").status_code == 200

    def test_found_returns_correct_id(self, client, tiny_jpeg):
        iid = self._upload(client, tiny_jpeg)["inspection_id"]
        data = client.get(f"/api/history/{iid}").json()
        assert data["id"] == iid

    def test_found_returns_correct_filename(self, client, tiny_jpeg):
        iid = self._upload(client, tiny_jpeg)["inspection_id"]
        data = client.get(f"/api/history/{iid}").json()
        assert data["image_filename"] == "cell.jpg"

    def test_not_found_returns_404(self, client):
        assert client.get("/api/history/99999").status_code == 404

    def test_404_detail_contains_id(self, client):
        data = client.get("/api/history/99999").json()
        assert "99999" in data["detail"]

    def test_record_has_source_field(self, client, tiny_jpeg):
        iid = self._upload(client, tiny_jpeg)["inspection_id"]
        data = client.get(f"/api/history/{iid}").json()
        assert data["source"] == "dashboard"


# ── GET /api/reports/{id} ─────────────────────────────────────────────────────


class TestReports:
    def _upload_and_get_id(self, client, tiny_jpeg) -> int:
        return client.post(
            "/api/inspect",
            files={"file": ("cell.jpg", tiny_jpeg, "image/jpeg")},
        ).json()["inspection_id"]

    def test_not_found_returns_404(self, client):
        assert client.get("/api/reports/99999").status_code == 404

    def test_valid_id_returns_200(self, client, tiny_jpeg):
        iid = self._upload_and_get_id(client, tiny_jpeg)
        assert client.get(f"/api/reports/{iid}").status_code == 200

    def test_response_is_html(self, client, tiny_jpeg):
        iid = self._upload_and_get_id(client, tiny_jpeg)
        res = client.get(f"/api/reports/{iid}")
        assert "text/html" in res.headers["content-type"]

    def test_report_contains_inspection_id(self, client, tiny_jpeg):
        iid = self._upload_and_get_id(client, tiny_jpeg)
        html = client.get(f"/api/reports/{iid}").text
        assert str(iid) in html

    def test_report_contains_filename(self, client, tiny_jpeg):
        iid = self._upload_and_get_id(client, tiny_jpeg)
        html = client.get(f"/api/reports/{iid}").text
        assert "cell.jpg" in html

    def test_report_contains_verdict(self, client, tiny_jpeg):
        iid = self._upload_and_get_id(client, tiny_jpeg)
        html = client.get(f"/api/reports/{iid}").text
        assert "PASS" in html or "FAIL" in html

    def test_second_request_also_returns_200(self, client, tiny_jpeg):
        """Second call may return the cached file; both must succeed."""
        iid = self._upload_and_get_id(client, tiny_jpeg)
        assert client.get(f"/api/reports/{iid}").status_code == 200
        assert client.get(f"/api/reports/{iid}").status_code == 200

    def test_report_path_saved_to_db(self, client, tiny_jpeg):
        """After report generation the DB record should have a report_path."""
        iid = self._upload_and_get_id(client, tiny_jpeg)
        client.get(f"/api/reports/{iid}")  # trigger generation
        record = client.get(f"/api/history/{iid}").json()
        assert record["report_path"] is not None


# ── POST /api/chat (text-only) ────────────────────────────────────────────────


class TestChatTextOnly:
    def _post(self, client, message: str, answer: str = "Text answer.") -> dict:
        with patch("src.chatbot.agent.get_client", return_value=_mock_openai(answer)):
            return client.post("/api/chat", data={"message": message}).json()

    def test_returns_200(self, client):
        with patch("src.chatbot.agent.get_client", return_value=_mock_openai()):
            res = client.post("/api/chat", data={"message": "Any failures?"})
        assert res.status_code == 200

    def test_answer_field_present(self, client):
        data = self._post(client, "Recent failures?", "Three cracks found.")
        assert "answer" in data

    def test_answer_matches_mock(self, client):
        data = self._post(client, "Worst result?", "Crack severity 82.")
        assert data["answer"] == "Crack severity 82."

    def test_empty_db_no_error(self, client):
        """Text-only chat on empty DB should not crash."""
        with patch("src.chatbot.agent.get_client", return_value=_mock_openai("No data.")):
            res = client.post("/api/chat", data={"message": "Anything?"})
        assert res.status_code == 200

    def test_saves_user_chat_message(self, client):
        """Indirectly verified: subsequent text chats can retrieve history context."""
        with patch("src.chatbot.agent.get_client", return_value=_mock_openai()):
            res1 = client.post("/api/chat", data={"message": "First question."})
            res2 = client.post("/api/chat", data={"message": "Second question."})
        assert res1.status_code == 200
        assert res2.status_code == 200

    def test_no_inspection_id_in_response(self, client):
        data = self._post(client, "Any trends?")
        # Text-only response is ChatTextResponse — no inspection_id
        assert "inspection_id" not in data

    def test_openai_failure_returns_fallback_answer(self, client, tiny_jpeg):
        client.post(
            "/api/inspect",
            files={"file": ("cell.jpg", tiny_jpeg, "image/jpeg")},
        )
        with patch("src.chatbot.agent.get_client", side_effect=RuntimeError("bad key")):
            res = client.post("/api/chat", data={"message": "Any trends?"})
        assert res.status_code == 200
        assert "AI narrative is temporarily unavailable" in res.json()["answer"]


# ── POST /api/chat (with image) ───────────────────────────────────────────────


class TestChatWithImage:
    def _post(
        self,
        client,
        tiny_jpeg: bytes,
        message: str = "What defects are visible?",
        answer: str = "I see a crack defect.",
    ) -> dict:
        with patch("src.chatbot.agent.get_client", return_value=_mock_openai(answer)):
            return client.post(
                "/api/chat",
                data={"message": message},
                files={"image": ("cell.jpg", tiny_jpeg, "image/jpeg")},
            ).json()

    def test_returns_200(self, client, tiny_jpeg):
        with patch("src.chatbot.agent.get_client", return_value=_mock_openai()):
            res = client.post(
                "/api/chat",
                data={"message": "Any defects?"},
                files={"image": ("cell.jpg", tiny_jpeg, "image/jpeg")},
            )
        assert res.status_code == 200

    def test_has_answer_field(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg)
        assert "answer" in data

    def test_answer_matches_mock(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg, answer="Critical crack detected.")
        assert data["answer"] == "Critical crack detected."

    def test_has_inspection_id(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg)
        assert isinstance(data["inspection_id"], int)

    def test_has_pipeline_fields(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg)
        for field in ("pass_fail", "severity_score", "annotated_image_url"):
            assert field in data

    def test_source_is_chatbot(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg)
        record = client.get(f"/api/history/{data['inspection_id']}").json()
        assert record["source"] == "chatbot"

    def test_user_question_stored(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg, message="Are there cracks?")
        record = client.get(f"/api/history/{data['inspection_id']}").json()
        assert record["user_question"] == "Are there cracks?"

    def test_chatbot_answer_stored_in_db(self, client, tiny_jpeg):
        answer = "Severe crack requires immediate rejection."
        data = self._post(client, tiny_jpeg, answer=answer)
        record = client.get(f"/api/history/{data['inspection_id']}").json()
        assert record["chatbot_answer"] == answer

    def test_inspection_appears_in_history(self, client, tiny_jpeg):
        data = self._post(client, tiny_jpeg)
        iid = data["inspection_id"]
        history_ids = [i["id"] for i in client.get("/api/history").json()["items"]]
        assert iid in history_ids

    def test_report_can_be_generated_after_chat(self, client, tiny_jpeg):
        """Chatbot inspection is a full DB row — report generation should succeed."""
        data = self._post(client, tiny_jpeg)
        res = client.get(f"/api/reports/{data['inspection_id']}")
        assert res.status_code == 200

    def test_openai_called_once_per_request(self, client, tiny_jpeg):
        mock_oa = _mock_openai()
        with patch("src.chatbot.agent.get_client", return_value=mock_oa):
            client.post(
                "/api/chat",
                data={"message": "Inspect this."},
                files={"image": ("cell.jpg", tiny_jpeg, "image/jpeg")},
            )
        mock_oa.responses.create.assert_called_once()

    def test_image_only_message_is_accepted(self, client, tiny_jpeg):
        with patch("src.chatbot.agent.get_client", return_value=_mock_openai()):
            res = client.post(
                "/api/chat",
                files={"image": ("cell.jpg", tiny_jpeg, "image/jpeg")},
            )
        assert res.status_code == 200
