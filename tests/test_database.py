"""Tests for the standalone database package (SQLAlchemy config, models, repository)."""

import pytest

from database import (
    check_db_connection,
    clear_detections,
    get_database_url,
    get_detection_stats,
    get_session,
    init_db,
    list_detections,
    log_detection,
    reset_engine,
)


@pytest.fixture
def temp_db(monkeypatch, tmp_path):
    db_file = tmp_path / "isolated.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    reset_engine()
    init_db()
    yield db_file
    reset_engine()


def test_database_url_and_connection(temp_db):
    assert str(temp_db.as_posix()) in get_database_url()
    assert check_db_connection() is True


def test_log_list_stats_and_clear(temp_db):
    with get_session() as session:
        first = log_detection(
            session,
            face_detected=True,
            faces=[{"box": [0, 0, 50, 50], "emotion": "Happy", "eyes": {}, "eyes_detected": 2}],
            emotion="Happy",
            eyes_detected=2,
            source="web",
        )
        second = log_detection(
            session,
            face_detected=False,
            faces=[],
            emotion=None,
            eyes_detected=0,
            source="desktop",
        )
        assert first["id"] == 1
        assert second["id"] == 2

        recent = list_detections(session, limit=10)
        assert [row["id"] for row in recent] == [2, 1]

        happy_only = list_detections(session, limit=10, emotion="Happy")
        assert len(happy_only) == 1 and happy_only[0]["emotion"] == "Happy"

        stats = get_detection_stats(session)
        assert stats == {
            "total_predictions": 2,
            "faces_detected_count": 1,
            "no_face_count": 1,
            "emotion_counts": {"Happy": 1},
        }

        deleted = clear_detections(session)
        assert deleted == 2
        assert list_detections(session, limit=10) == []
