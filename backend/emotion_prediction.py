"""
Technology : Scikit-learn (prediction) + OpenCV pipeline glue
File       : backend/emotion_prediction.py
Purpose    : Predict the facial expression for a face image or a full frame.

This file is shared by the FastAPI backend and the desktop app, and contains no
webcam or web code. The classifier uses ONLY the full-face HOG features (the same as in
training). Eye detection is returned as extra information and does not change the result.
The model returns a class label only: no confidence percentage is invented.
"""

from backend.dataset_loader import EMOTION_LABELS
from backend.eye_detection import EyeDetector, count_eyes
from backend.face_detection import FaceDetector, crop_face
from backend.hog_extractor import extract_hog_features
from backend.model_loader import load_model


class PredictionError(Exception):
    """Raised when a prediction cannot be made."""


def predict_expression(face_image, bundle=None):
    """
    Predict the expression label (e.g. "Happy") for ONE face image (gray or BGR, any size).
    """
    bundle = bundle or load_model()
    try:
        features = extract_hog_features(face_image).reshape(1, -1)
        class_id = int(bundle["pipeline"].predict(features)[0])
    except Exception as exc:
        raise PredictionError(f"Prediction failed: {exc}") from exc
    return bundle["labels"].get(class_id, EMOTION_LABELS.get(class_id, "Unknown"))


class ExpressionAnalyzer:
    """Combines face detection, eye detection and the SVM model for a whole frame."""

    def __init__(self, bundle=None, face_detector=None, eye_detector=None):
        """Create the analyzer. Components are created automatically when not given."""
        self.bundle = bundle or load_model()
        self.face_detector = face_detector or FaceDetector()
        self.eye_detector = eye_detector or EyeDetector()

    def analyze(self, frame_bgr):
        """
        Analyze a BGR frame. Returns a dictionary:
        {"face_detected": bool, "emotion": str or None, "faces": [ {box, emotion, eyes}, ... ]}
        The first face is the largest one and defines the main "emotion".
        """
        boxes = self.face_detector.detect(frame_bgr)
        faces = []
        for box in boxes:
            face_crop = crop_face(frame_bgr, box)
            emotion = predict_expression(face_crop, self.bundle)
            eyes = self.eye_detector.detect(frame_bgr, box)
            faces.append({"box": list(box), "emotion": emotion, "eyes": eyes,
                          "eyes_detected": count_eyes(eyes)})
        return {
            "face_detected": bool(faces),
            "emotion": faces[0]["emotion"] if faces else None,
            "faces": faces,
        }
