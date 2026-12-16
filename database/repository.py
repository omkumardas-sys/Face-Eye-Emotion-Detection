"""
Technology : SQLAlchemy 2.0 (Data access repository)
File       : database/repository.py
Purpose    : CRUD and aggregation helpers for emotion detection logs.
"""

import json

from sqlalchemy import delete, func, select

from database.models import DetectionLog


def log_detection(
    session,
    *,
    face_detected,
    faces,
    emotion=None,
    eyes_detected=0,
    source="web",
):
    """Insert a detection metadata record and return its serialized dictionary."""
    faces_list = list(faces or [])
    record = DetectionLog(
        source=source,
        face_detected=bool(face_detected),
        faces_count=len(faces_list),
        eyes_detected=int(eyes_detected),
        emotion=emotion,
        faces_json=json.dumps(faces_list) if faces_list else None,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record.to_dict()


def list_detections(session, *, limit=20, emotion=None):
    """Return the most recent detection logs, optionally filtered by emotion label."""
    safe_limit = max(1, min(int(limit), 100))
    stmt = select(DetectionLog)
    if emotion:
        stmt = stmt.where(DetectionLog.emotion == emotion)
    stmt = stmt.order_by(DetectionLog.created_at.desc(), DetectionLog.id.desc()).limit(safe_limit)
    rows = session.scalars(stmt).all()
    return [row.to_dict() for row in rows]


def get_detection_stats(session):
    """Compute aggregate counts across all stored detection logs."""
    total = session.scalar(select(func.count(DetectionLog.id))) or 0
    faces_detected = (
        session.scalar(
            select(func.count(DetectionLog.id)).where(DetectionLog.face_detected.is_(True))
        )
        or 0
    )
    emotion_rows = session.execute(
        select(DetectionLog.emotion, func.count(DetectionLog.id))
        .where(DetectionLog.emotion.is_not(None))
        .group_by(DetectionLog.emotion)
        .order_by(func.count(DetectionLog.id).desc())
    ).all()
    emotion_counts = {label: int(count) for label, count in emotion_rows}
    return {
        "total_predictions": int(total),
        "faces_detected_count": int(faces_detected),
        "no_face_count": int(total - faces_detected),
        "emotion_counts": emotion_counts,
    }


def clear_detections(session):
    """Delete all stored detection logs and return the number of removed rows."""
    result = session.execute(delete(DetectionLog))
    session.commit()
    return int(result.rowcount or 0)
