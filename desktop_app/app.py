"""
Technology : OpenCV desktop application (independent of the browser app)
File       : desktop_app/app.py
Purpose    : Real-time webcam expression recognition. Press Q to quit.

Run:  python -m desktop_app.app          (optional: --camera 1)
"""

import argparse

from backend.emotion_prediction import ExpressionAnalyzer
from backend.face_detection import FaceDetectionError
from backend.model_loader import ModelNotFoundError
from desktop_app.display import close_windows, draw_results, show_frame
from desktop_app.webcam import Webcam, WebcamError


def run(camera_index=0, predict_every=3):
    """Main loop. The model runs every few frames to keep the video smooth."""
    try:
        analyzer = ExpressionAnalyzer()
    except (ModelNotFoundError, FaceDetectionError) as error:
        print(f"ERROR: {error}")
        return 1
    try:
        webcam = Webcam(camera_index)
    except WebcamError as error:
        print(f"ERROR: {error}")
        return 1

    analysis = {"faces": [], "face_detected": False, "emotion": None}
    frame_count = 0
    try:
        while True:
            frame = webcam.read()
            if frame_count % predict_every == 0:
                analysis = analyzer.analyze(frame)
            frame_count += 1
            if show_frame(draw_results(frame, analysis)):
                break
    except WebcamError as error:
        print(f"ERROR: {error}")
        return 1
    finally:
        webcam.release()
        close_windows()
    return 0


def main():
    """Parse arguments and start the application."""
    parser = argparse.ArgumentParser(description="Desktop facial expression recognition")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    raise SystemExit(run(parser.parse_args().camera))


if __name__ == "__main__":
    main()
