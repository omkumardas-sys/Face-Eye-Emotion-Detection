"""Tests for upload validation (pure Python) and API endpoints (FastAPI TestClient)."""

import cv2
import numpy as np
import pytest

from api.validation import ValidationError, decode_image, detect_image_format, validate_upload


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


# ---------- endpoints (skipped automatically if FastAPI/httpx are not installed) ----------
@pytest.fixture
def client(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from api.main import app
    from backend.model_loader import clear_model_cache
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing_model.pkl"))
    clear_model_cache()
    return TestClient(app)


def test_health_reports_model_missing(client):
    data = client.get("/api/health").json()
    assert data["status"] == "ok" and data["model_loaded"] is False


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


def test_predict_success_shape_with_mocked_analyzer(client, monkeypatch):
    class FakeAnalyzer:
        def analyze(self, frame):
            return {"face_detected": True, "emotion": "Happy", "faces": [
                {"box": [1, 2, 3, 4], "emotion": "Happy", "eyes": {"left": None, "right": None},
                 "eyes_detected": 0}]}

    import api.routes as routes
    monkeypatch.setattr(routes, "get_analyzer", lambda: FakeAnalyzer())
    res = client.post("/api/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    body = res.json()
    assert res.status_code == 200 and body["success"] is True and body["emotion"] == "Happy"
    assert "confidence" not in body
