"""
Technology : OpenCV (drawing and window display)
File       : desktop_app/display.py
Purpose    : Draw face/eye rectangles and the expression text, and show the window.
"""

import cv2

from backend.eye_detection import draw_eye_boxes
from backend.face_detection import draw_face_boxes

WINDOW_NAME = "Face and Eye Expression Recognition (press Q to quit)"


def draw_results(frame, analysis):
    """Draw boxes and labels for every analyzed face onto the frame."""
    for face in analysis["faces"]:
        draw_face_boxes(frame, [tuple(face["box"])])
        draw_eye_boxes(frame, face["eyes"])
        x, y, _, _ = face["box"]
        cv2.putText(frame, face["emotion"], (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    if not analysis["faces"]:
        cv2.putText(frame, "No face detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    return frame


def show_frame(frame):
    """Show the frame. Returns True if the user pressed Q (or Esc) to quit."""
    cv2.imshow(WINDOW_NAME, frame)
    key = cv2.waitKey(1) & 0xFF
    return key in (ord("q"), ord("Q"), 27)


def close_windows():
    """Close all OpenCV windows."""
    cv2.destroyAllWindows()
