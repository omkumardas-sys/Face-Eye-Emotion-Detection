"""
Technology : FastAPI (routes)
File       : backend/routes.py
Purpose    : Define API endpoints for inference (/api/health, /api/emotions, /api/predict)
             and database-backed history/analytics (/api/history, /api/stats).

Uploaded images are processed in memory and never saved to disk or the database.
Only detection summary metadata is persisted in the database.
"""

import logging

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from backend.dataset_loader import EMOTION_LABELS
from backend.emotion_prediction import ExpressionAnalyzer, PredictionError
from backend.face_detection import FaceDetectionError
from backend.model_loader import ModelNotFoundError, is_model_loaded, load_model
from backend.validation import ValidationError, decode_image, get_max_upload_bytes, validate_upload
from database import (
    check_db_connection,
    clear_detections,
    ensure_db_ready,
    get_detection_stats,
    get_session,
    list_detections,
    log_detection,
)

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


def _record_prediction(face_detected, faces, emotion=None, eyes_detected=0, source="web"):
    """Persist detection metadata to the separate database layer."""
    ensure_db_ready()
    with get_session() as session:
        return log_detection(
            session,
            face_detected=face_detected,
            faces=faces,
            emotion=emotion,
            eyes_detected=eyes_detected,
            source=source,
        )


def _fetch_history(limit, emotion):
    """Read recent detection logs from the database."""
    ensure_db_ready()
    with get_session() as session:
        return list_detections(session, limit=limit, emotion=emotion)


def _fetch_stats():
    """Read aggregate detection statistics from the database."""
    ensure_db_ready()
    with get_session() as session:
        return get_detection_stats(session)


def _delete_history():
    """Clear all stored detection logs from the database."""
    ensure_db_ready()
    with get_session() as session:
        return clear_detections(session)


@router.get("/health")
async def health():
    """Report backend status, ML model status, and database connectivity."""
    db_ok = await run_in_threadpool(check_db_connection)
    return {
        "status": "ok",
        "model_loaded": is_model_loaded(),
        "database_connected": db_ok,
    }


@router.get("/emotions")
async def emotions():
    """Return the seven supported expression categories."""
    return {"emotions": [EMOTION_LABELS[i] for i in sorted(EMOTION_LABELS)]}


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    save_log: bool = Query(default=True, description="Store detection metadata in the database"),
    source: str = Query(default="web", max_length=32, description="Client source identifier"),
):
    """Receive an image, detect face/eyes, classify the expression, log metadata, and return JSON."""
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
        log_id = None
        if save_log:
            try:
                saved = await run_in_threadpool(_record_prediction, False, [], None, 0, source)
                log_id = saved["id"]
            except Exception:
                logger.exception("Failed to store no-face detection log")
        # Not an error: a live camera often has moments without a face.
        return {
            "success": False,
            "face_detected": False,
            "eyes_detected": 0,
            "emotion": None,
            "faces": [],
            "log_id": log_id,
            "message": "No face detected in the image",
        }

    main_face = result["faces"][0]
    log_id = None
    if save_log:
        try:
            saved = await run_in_threadpool(
                _record_prediction,
                True,
                result["faces"],
                main_face["emotion"],
                main_face["eyes_detected"],
                source,
            )
            log_id = saved["id"]
        except Exception:
            logger.exception("Failed to store detection log")

    return {
        "success": True,
        "face_detected": True,
        "eyes_detected": main_face["eyes_detected"],
        "emotion": main_face["emotion"],
        "faces": result["faces"],
        "log_id": log_id,
        "message": "Facial expression classified successfully",
    }


@router.get("/history")
async def history(
    limit: int = Query(default=20, ge=1, le=100),
    emotion: str | None = Query(default=None),
):
    """Return recent detection records from the database."""
    try:
        items = await run_in_threadpool(_fetch_history, limit, emotion)
    except Exception as error:
        logger.exception("Database error in GET /api/history")
        return error_response(500, f"Database error: {error}")
    return {"items": items, "count": len(items)}


@router.get("/stats")
async def stats():
    """Return aggregate emotion detection statistics from the database."""
    try:
        summary = await run_in_threadpool(_fetch_stats)
    except Exception as error:
        logger.exception("Database error in GET /api/stats")
        return error_response(500, f"Database error: {error}")
    return summary


@router.delete("/history")
async def clear_history():
    """Delete all stored detection history records from the database."""
    try:
        deleted = await run_in_threadpool(_delete_history)
    except Exception as error:
        logger.exception("Database error in DELETE /api/history")
        return error_response(500, f"Database error: {error}")
    return {"deleted": deleted, "message": "Detection history cleared"}
