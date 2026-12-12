"""
Technology : OpenCV (Haar Cascade) + MediaPipe (optional)
File       : backend/face_detection.py
Purpose    : Find faces in an image and return their coordinates (x, y, w, h).

Backends
* "mediapipe" : MediaPipe Face Detection (only if the classic mediapipe.solutions API exists)
* "haar"      : OpenCV Haar Cascade (always available with opencv-python)
* "auto"      : try MediaPipe first, silently fall back to Haar Cascade
"""

import os
from pathlib import Path

import cv2
import numpy as np

FACE_CASCADE_NAME = "haarcascade_frontalface_default.xml"


class FaceDetectionError(Exception):
    """Raised when the face detector cannot be created."""


def find_cascade_file(name):
    """
    Look for an OpenCV cascade XML file. Returns its path or None.

    Searched in: cv2.data (OpenCV 4.x wheels), the cv2 package folder, backend/cascades/.
    Note: OpenCV 5.x wheels do not ship these files; use "pip install opencv-python<5".
    """
    folders = []
    data_module = getattr(cv2, "data", None)
    if data_module is not None and hasattr(data_module, "haarcascades"):
        folders.append(Path(data_module.haarcascades))
    folders.append(Path(cv2.__file__).resolve().parent / "data")
    folders.append(Path(__file__).resolve().parent / "cascades")
    for folder in folders:
        if (folder / name).is_file():
            return str(folder / name)
    return None


def _cascade_path(name):
    """Return the full path of an OpenCV cascade file, or raise a clear error."""
    path = find_cascade_file(name)
    if path is None:
        raise FaceDetectionError(
            f"OpenCV cascade file {name} not found. Fix: pip install \"opencv-python<5\""
        )
    return path


def enhance_for_detection(image):
    """Convert to gray and apply CLAHE so detection works in dark or bright rooms."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


class FaceDetector:
    """Detect faces with MediaPipe (if available) or OpenCV Haar Cascade."""

    def __init__(self, backend=None):
        """Create the detector. backend: auto | haar | mediapipe (default from FACE_BACKEND)."""
        backend = (backend or os.environ.get("FACE_BACKEND", "auto")).lower()
        if backend not in {"auto", "haar", "mediapipe"}:
            raise FaceDetectionError(f"Unknown face backend: {backend}")
        self._mp_detector = None
        self._cascade = None
        self._sk_cascade = None
        self.backend_name = "haar"

        if backend in {"auto", "mediapipe"}:
            self._mp_detector = self._try_create_mediapipe()
            if self._mp_detector is not None:
                self.backend_name = "mediapipe"
            elif backend == "mediapipe":
                raise FaceDetectionError(
                    "MediaPipe (mediapipe.solutions) is not available. "
                    "Use FACE_BACKEND=haar or install requirements-mediapipe.txt."
                )
        if self._mp_detector is None:
            self._cascade = self._try_create_haar()
            if self._cascade is None:
                # Fallback that needs no OpenCV data files: scikit-image LBP face cascade
                self._sk_cascade = self._try_create_skimage_cascade()
                if self._sk_cascade is None:
                    raise FaceDetectionError(
                        "No face detector available. Fix: pip install \"opencv-python<5\""
                    )
                self.backend_name = "skimage-lbp"

    @staticmethod
    def _try_create_haar():
        """Return a loaded Haar face cascade or None."""
        path = find_cascade_file(FACE_CASCADE_NAME)
        if path is None:
            return None
        try:
            cascade = cv2.CascadeClassifier(path)
        except Exception:
            return None
        return None if cascade.empty() else cascade

    @staticmethod
    def _try_create_skimage_cascade():
        """Return scikit-image's LBP frontal-face cascade or None."""
        try:
            from skimage import data as sk_data
            from skimage.feature import Cascade
            return Cascade(sk_data.lbp_frontal_face_cascade_filename())
        except Exception:
            return None

    @staticmethod
    def _try_create_mediapipe():
        """Return a MediaPipe face detector or None when it is not usable."""
        try:
            import mediapipe as mp
            return mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.5
            )
        except Exception:
            return None

    def detect(self, image_bgr):
        """
        Detect all faces. Returns a list of (x, y, w, h) tuples, largest face first.
        Returns an empty list when no face is found.
        """
        if image_bgr is None or image_bgr.size == 0:
            return []
        boxes = []
        if self._mp_detector is not None:
            try:
                boxes = self._detect_mediapipe(image_bgr)
            except Exception:
                boxes = []
            if not boxes and self._cascade is None:
                # MediaPipe found nothing: try Haar once as a second opinion
                try:
                    self._cascade = cv2.CascadeClassifier(_cascade_path(FACE_CASCADE_NAME))
                except FaceDetectionError:
                    self._cascade = None
        if not boxes and self._cascade is not None and not self._cascade.empty():
            boxes = self._detect_haar(image_bgr)
        if not boxes and self._sk_cascade is not None:
            boxes = self._detect_skimage(image_bgr)
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    def _detect_haar(self, image_bgr):
        """Haar Cascade detection on a contrast-enhanced gray image."""
        gray = enhance_for_detection(image_bgr)
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        return [tuple(int(v) for v in f) for f in faces]

    def _detect_skimage(self, image_bgr):
        """Fallback detection with scikit-image's LBP cascade."""
        gray = enhance_for_detection(image_bgr)
        height, width = gray.shape
        found = self._sk_cascade.detect_multi_scale(
            img=gray, scale_factor=1.2, step_ratio=1, min_size=(60, 60), max_size=(width, height)
        )
        boxes = []
        for det in found:
            x, y = max(0, int(det["c"])), max(0, int(det["r"]))
            boxes.append((x, y, int(det["width"]), int(det["height"])))
        return boxes

    def _detect_mediapipe(self, image_bgr):
        """MediaPipe detection; converts relative boxes to pixel boxes."""
        height, width = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._mp_detector.process(rgb)
        boxes = []
        for det in result.detections or []:
            rel = det.location_data.relative_bounding_box
            x, y = max(0, int(rel.xmin * width)), max(0, int(rel.ymin * height))
            w = min(int(rel.width * width), width - x)
            h = min(int(rel.height * height), height - y)
            if w > 20 and h > 20:
                boxes.append((x, y, w, h))
        return boxes


def crop_face(image, box, margin=0.0):
    """Crop a face from the image. margin = extra border as a fraction of box size."""
    x, y, w, h = box
    dx, dy = int(w * margin), int(h * margin)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(image.shape[1], x + w + dx), min(image.shape[0], y + h + dy)
    return image[y0:y1, x0:x1]


def draw_face_boxes(image, boxes, color=(0, 200, 0)):
    """Draw green rectangles around faces (modifies and returns the image)."""
    for x, y, w, h in boxes:
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    return image
