"""Standalone database package for Face and Eye Expression Recognition."""

from database.config import (
    check_db_connection,
    ensure_db_ready,
    get_database_url,
    get_engine,
    get_session,
    get_session_factory,
    init_db,
    reset_engine,
)
from database.models import Base, DetectionLog
from database.repository import (
    clear_detections,
    get_detection_stats,
    list_detections,
    log_detection,
)

__all__ = [
    "Base",
    "DetectionLog",
    "check_db_connection",
    "clear_detections",
    "ensure_db_ready",
    "get_database_url",
    "get_detection_stats",
    "get_engine",
    "get_session",
    "get_session_factory",
    "init_db",
    "list_detections",
    "log_detection",
    "reset_engine",
]
