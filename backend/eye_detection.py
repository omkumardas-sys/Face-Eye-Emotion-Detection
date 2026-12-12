"""
Technology : OpenCV (Haar Cascade for eyes)
File       : backend/eye_detection.py
Purpose    : Find the left and right eye inside a detected face.

Eyes are only used for status/visual feedback. They are NOT used as input to the
emotion classifier, because eyes alone are not a reliable emotion signal.
"Left"/"right" means the PERSON's left/right eye (the left eye appears on the right
side of the image).
"""

import cv2

from backend.face_detection import enhance_for_detection, find_cascade_file

EYE_CASCADE_NAME = "haarcascade_eye.xml"


class EyeDetector:
    """Detect both eyes inside a face rectangle using an OpenCV Haar Cascade."""

    def __init__(self):
        """Load the eye cascade. If it is missing, eyes are simply reported as not detected."""
        self._cascade = None
        path = find_cascade_file(EYE_CASCADE_NAME)
        if path is not None:
            cascade = cv2.CascadeClassifier(path)
            if not cascade.empty():
                self._cascade = cascade
        self.available = self._cascade is not None

    def detect(self, image_bgr, face_box):
        """
        Detect eyes inside face_box = (x, y, w, h).

        Returns {"left": (x,y,w,h) or None, "right": (x,y,w,h) or None}
        in full-image coordinates. Closed or hidden eyes give None.
        """
        result = {"left": None, "right": None}
        if self._cascade is None or image_bgr is None or image_bgr.size == 0:
            return result
        fx, fy, fw, fh = face_box
        gray = enhance_for_detection(image_bgr)
        # Eyes are in the upper part of the face: this removes nose/mouth false hits.
        roi = gray[fy: fy + int(fh * 0.6), fx: fx + fw]
        if roi.size == 0:
            return result
        min_size = max(12, fw // 8)
        eyes = self._cascade.detectMultiScale(
            roi, scaleFactor=1.1, minNeighbors=6, minSize=(min_size, min_size)
        )
        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        mid_x = fw / 2
        for ex, ey, ew, eh in eyes:
            box = (int(fx + ex), int(fy + ey), int(ew), int(eh))
            side = "left" if (ex + ew / 2) > mid_x else "right"  # mirrored view
            if result[side] is None:
                result[side] = box
        return result


def count_eyes(eyes):
    """Return how many eyes were found in the dictionary from EyeDetector.detect()."""
    return sum(1 for box in eyes.values() if box is not None)


def draw_eye_boxes(image, eyes, color=(255, 120, 0)):
    """Draw blue-ish rectangles around detected eyes (modifies and returns the image)."""
    for side, box in eyes.items():
        if box is None:
            continue
        x, y, w, h = box
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        cv2.putText(image, f"{side} eye", (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return image
