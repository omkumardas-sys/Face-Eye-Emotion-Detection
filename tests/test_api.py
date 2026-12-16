"""Tests for upload validation, standalone backend API endpoints, CORS, and DB integration."""

import cv2
import numpy as np
import pytest

from backend.validation import ValidationError, decode_image, detect_image_format, validate_upload


def png_bytes(size=100):
    """Create a small valid PNG in memory."""
    img = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


# ---------- manual validation (no web framework needed) ----------
def test_valid_png_passes():
    assert validate_upload("image/png", png_bytes()) == "png"


def test_empty_file_rejected():
    with pytest.raises(ValidationError) as e:
        validate_upload("image/png", b"")
    assert e.value.status_code == 400


def test_wrong_content_type_rejected():
    with pytest.raises(ValidationError) as e:
        validate_upload("text/plain", png_bytes())
    assert e.value.status_code == 415


def test_fake_image_content_rejected():
    with pytest.raises(ValidationError) as e:
        validate_upload("image/png", b"this is just text")
    assert e.value.status_code == 415


def test_too_large_rejected():
    with pytest.raises(ValidationError) as e:
        validate_upload("image/png", png_bytes(), max_bytes=100)
    assert e.value.status_code == 413


def test_corrupt_image_cannot_be_decoded():
    corrupt = b"\x89PNG\r\n\x1a\n" + b"garbage"
    assert detect_image_format(corrupt) == "png"
    with pytest.raises(ValidationError) as e:
        decode_image(corrupt)
    assert e.value.status_code == 422


# ---------- endpoints (isolated temp SQLite DB, no real camera) ----------
@pytest.fixture
def client(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from backend.model_loader import clear_model_cache
    from database import reset_engine

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing_model.pkl"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    clear_model_cache()
    reset_engine()

    with TestClient(create_app()) as test_client:
        yield test_client

    reset_engine()


def test_root_returns_api_info_not_frontend_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/json")
    assert res.json()["status"] == "ok"


def test_cors_allows_separate_frontend_origin(client):
    res = client.options(
        "/api/health",
        headers={"Origin": "http://127.0.0.1:3000", "Access-Control-Request-Method": "GET"},
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://127.0.0.1:3000"


def test_health_reports_model_missing_and_db_connected(client):
    data = client.get("/api/health").json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is False
    assert data["database_connected"] is True


def test_emotions_endpoint(client):
    data = client.get("/api/emotions").json()
    assert data["emotions"] == ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def test_predict_rejects_text_file(client):
    res = client.post("/api/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert res.status_code == 415 and res.json()["success"] is False


def test_predict_rejects_empty_file(client):
    res = client.post("/api/predict", files={"file": ("a.png", b"", "image/png")})
    assert res.status_code == 400


def test_predict_without_model_returns_503(client):
    res = client.post("/api/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert res.status_code == 503
    assert "model_training" in res.json()["error"]


def test_predict_logs_to_database_and_history_endpoints(client, monkeypatch):
    class FakeAnalyzer:
        def analyze(self, frame):
            return {
                "face_detected": True,
                "emotion": "Happy",
                "faces": [
                    {
                        "box": [1, 2, 3, 4],
                        "emotion": "Happy",
                        "eyes": {"left": [2, 3, 1, 1], "right": None},
                        "eyes_detected": 1,
                    }
                ],
            }

    import backend.routes as routes

    monkeypatch.setattr(routes, "get_analyzer", lambda: FakeAnalyzer())
    res = client.post("/api/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    body = res.json()
    assert res.status_code == 200 and body["success"] is True and body["emotion"] == "Happy"
    assert body["log_id"] == 1
    assert "confidence" not in body

    history = client.get("/api/history").json()
    assert history["count"] == 1
    assert history["items"][0]["emotion"] == "Happy"
    assert history["items"][0]["eyes_detected"] == 1

    stats = client.get("/api/stats").json()
    assert stats["total_predictions"] == 1
    assert stats["faces_detected_count"] == 1
    assert stats["emotion_counts"] == {"Happy": 1}

    cleared = client.delete("/api/history").json()
    assert cleared["deleted"] == 1
    assert client.get("/api/history").json()["count"] == 0


def test_predict_respects_save_log_false(client, monkeypatch):
    class FakeAnalyzer:
        def analyze(self, frame):
            return {"face_detected": False, "emotion": None, "faces": []}

    import backend.routes as routes

    monkeypatch.setattr(routes, "get_analyzer", lambda: FakeAnalyzer())
    res = client.post(
        "/api/predict?save_log=false",
        files={"file": ("a.png", png_bytes(), "image/png")},
    )
    body = res.json()
    assert res.status_code == 200 and body["face_detected"] is False and body["log_id"] is None
    assert client.get("/api/stats").json()["total_predictions"] == 0
