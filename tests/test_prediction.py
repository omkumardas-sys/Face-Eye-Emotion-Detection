"""Tests for training, model loading and prediction (uses tiny SYNTHETIC data, no webcam)."""

import numpy as np
import pytest

from backend.emotion_prediction import ExpressionAnalyzer, PredictionError, predict_expression
from backend.model_loader import ModelNotFoundError, clear_model_cache, is_model_loaded, load_model
from backend.model_training import train_model
from tests.helpers import make_dataset, make_image


class FakePipeline:
    """Mocked model output: always predicts class 3 (Happy)."""

    def predict(self, features):
        assert features.shape == (1, 900)
        return np.array([3])


FAKE_BUNDLE = {"pipeline": FakePipeline(),
               "labels": {0: "Angry", 1: "Disgust", 2: "Fear", 3: "Happy", 4: "Sad",
                          5: "Surprise", 6: "Neutral"}}


def test_missing_model_file_raises(tmp_path):
    clear_model_cache()
    with pytest.raises(ModelNotFoundError) as error:
        load_model(tmp_path / "nope.pkl")
    assert "model_training" in str(error.value)
    assert is_model_loaded(tmp_path / "nope.pkl") is False


def test_broken_model_file_raises(tmp_path):
    clear_model_cache()
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelNotFoundError):
        load_model(bad)


def test_mocked_prediction_returns_label():
    assert predict_expression(make_image(0), FAKE_BUNDLE) == "Happy"


def test_prediction_error_on_bad_input():
    with pytest.raises(PredictionError):
        predict_expression(None, FAKE_BUNDLE)


def test_training_saves_and_loads_real_pipeline(tmp_path):
    clear_model_cache()
    out = tmp_path / "model.pkl"
    report = train_model(make_dataset(per_class=15), "linear", output_path=out, verbose=False)
    assert out.is_file() and (tmp_path / "training_report.json").is_file()
    assert report["test"]["samples"] == 21
    bundle = load_model(out, force_reload=True)
    label = predict_expression(make_image(5, seed=999), bundle)
    assert label in bundle["labels"].values()


def test_analyzer_with_fake_detectors():
    class FakeFace:
        def detect(self, frame):
            return [(10, 10, 60, 60)]

    class FakeEyes:
        def detect(self, frame, box):
            return {"left": (20, 20, 10, 10), "right": None}

    frame = np.random.randint(0, 255, (120, 120, 3), dtype=np.uint8)
    result = ExpressionAnalyzer(FAKE_BUNDLE, FakeFace(), FakeEyes()).analyze(frame)
    assert result["emotion"] == "Happy" and result["faces"][0]["eyes_detected"] == 1


def test_analyzer_no_face():
    class NoFace:
        def detect(self, frame):
            return []

    result = ExpressionAnalyzer(FAKE_BUNDLE, NoFace(), object()).analyze(np.zeros((100, 100, 3), np.uint8))
    assert result["face_detected"] is False and result["emotion"] is None
