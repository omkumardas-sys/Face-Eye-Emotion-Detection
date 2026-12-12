"""
Technology : FastAPI (routes)
File       : api/routes.py
Purpose    : Define the API endpoints /api/health, /api/emotions and /api/predict.

Responses are plain dictionaries (JSONResponse), so no Pydantic models are written here.
Uploaded images are processed in memory and never saved to disk.
"""

import logging

from fastapi import APIRouter, File, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from api.validation import ValidationError, decode_image, get_max_upload_bytes, validate_upload
from backend.dataset_loader import EMOTION_LABELS
from backend.emotion_prediction import ExpressionAnalyzer, PredictionError
from backend.face_detection import FaceDetectionError
from backend.model_loader import ModelNotFoundError, is_model_loaded, load_model

router = APIRouter(prefix="/api")
logger = logging.getLogger("emotion_api")

_analyzer = None
_analyzer_model = None


def get_analyzer():
    """Create the analyzer once and reuse it (loading detectors for every request is slow)."""
    global _analyzer, _analyzer_model
    bundle = load_model()
    if _analyzer is None or _analyzer_model is not bundle:
        _analyzer = ExpressionAnalyzer(bundle=bundle)
        _analyzer_model = bundle
    return _analyzer


def error_response(status_code, message):
    """Return a JSON error with the given HTTP status."""
    return JSONResponse(status_code=status_code, content={"success": False, "error": message})


@router.get("/health")
async def health():
    """Report that the backend runs and whether the ML model is loaded."""
    return {"status": "ok", "model_loaded": is_model_loaded()}


@router.get("/emotions")
async def emotions():
    """Return the seven supported expression categories."""
    return {"emotions": [EMOTION_LABELS[i] for i in sorted(EMOTION_LABELS)]}


@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Receive an image, detect face/eyes, classify the expression and return JSON."""
    try:
        data = await file.read(get_max_upload_bytes() + 1)
        validate_upload(file.content_type, data)
        image = decode_image(data)
    except ValidationError as error:
        return error_response(error.status_code, error.message)
    finally:
        await file.close()

    try:
        analyzer = await run_in_threadpool(get_analyzer)
        result = await run_in_threadpool(analyzer.analyze, image)
    except ModelNotFoundError as error:
        return error_response(503, str(error))
    except (FaceDetectionError, PredictionError) as error:
        return error_response(500, str(error))
    except Exception as error:  # any other bug: return readable JSON instead of plain text
        logger.exception("Unexpected error in /api/predict")
        return error_response(500, f"{type(error).__name__}: {error}")

    if not result["face_detected"]:
        # Not an error: a live camera often has moments without a face.
        return {"success": False, "face_detected": False, "eyes_detected": 0, "emotion": None,
                "faces": [], "message": "No face detected in the image"}

    main_face = result["faces"][0]
    return {
        "success": True,
        "face_detected": True,
        "eyes_detected": main_face["eyes_detected"],
        "emotion": main_face["emotion"],
        "faces": result["faces"],
        "message": "Facial expression classified successfully",
    }
