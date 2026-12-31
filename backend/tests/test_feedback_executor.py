"""
Tests for the /api/feedback endpoint, covering the move of the blocking
db.save_feedback(...) call off the event loop and into the shared
general_executor threadpool.

Run with: pytest tests/test_feedback_executor.py -v
"""
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


VALID_BODY = {
    "scan_db_id": 1,
    "is_correct": True,
    "corrected_diagnosis": None,
    "comments": "looks fine",
}


def test_feedback_submission_still_succeeds():
    from app.main import app
    client = TestClient(app)

    with patch("app.db.save_feedback", return_value=None) as mock_save:
        response = client.post("/api/feedback", json=VALID_BODY)

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Feedback recorded, thank you."}
    assert mock_save.called


def test_feedback_submission_with_slow_db_call_still_completes():
    from app.main import app
    client = TestClient(app)

    def slow_save(*args, **kwargs):
        time.sleep(0.2)
        return None

    with patch("app.db.save_feedback", side_effect=slow_save):
        response = client.post("/api/feedback", json=VALID_BODY)

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Feedback recorded, thank you."}


def test_feedback_submission_db_error_still_returns_500():
    from app.main import app
    client = TestClient(app)

    with patch("app.db.save_feedback", side_effect=Exception("boom")):
        response = client.post("/api/feedback", json=VALID_BODY)

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "Failed to save feedback" in detail
    assert "boom" in detail


def test_feedback_validation_still_rejects_bad_body():
    from app.main import app
    client = TestClient(app)

    bad_body = {
        "is_correct": True,
        "comments": "missing scan_db_id",
    }
    response = client.post("/api/feedback", json=bad_body)
    assert response.status_code == 422
