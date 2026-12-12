"""
Technology : OpenCV (VideoCapture)
File       : desktop_app/webcam.py
Purpose    : Open the laptop webcam and read frames.
"""

import cv2


class WebcamError(Exception):
    """Raised when the webcam cannot be opened or read."""


class Webcam:
    """Simple wrapper around cv2.VideoCapture."""

    def __init__(self, camera_index=0, width=640, height=480):
        """Open the camera. Raises WebcamError if it cannot be opened."""
        self.capture = cv2.VideoCapture(camera_index)
        if not self.capture.isOpened():
            raise WebcamError(
                f"Could not open camera {camera_index}. Close other apps using the camera, "
                "or try another index with --camera 1."
            )
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        """Return the next BGR frame. Raises WebcamError if reading fails."""
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise WebcamError("Failed to read a frame from the camera.")
        return frame

    def release(self):
        """Release the camera."""
        self.capture.release()
