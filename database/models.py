"""
Technology : SQLAlchemy ORM (Declarative models)
File       : database/models.py
Purpose    : Define relational database tables for storing emotion detection metadata.
"""

from datetime import datetime, timezone
import json

from sqlalchemy import Boolean, DateTime, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for all ORM models."""


class DetectionLog(Base):
    """Stores metadata for one frame/image emotion analysis (never stores raw images)."""

    __tablename__ = "detection_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )
    source: Mapped[str] = mapped_column(String(32), default="web", nullable=False)
    face_detected: Mapped[bool] = mapped_column(Boolean, nullable=False)
    faces_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    eyes_detected: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    emotion: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    faces_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    def to_dict(self):
        """Serialize this log record into a plain JSON-friendly dictionary."""
        created = self.created_at
        if created is not None and created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return {
            "id": self.id,
            "created_at": created.isoformat() if created else None,
            "source": self.source,
            "face_detected": self.face_detected,
            "faces_count": self.faces_count,
            "eyes_detected": self.eyes_detected,
            "emotion": self.emotion,
            "faces": json.loads(self.faces_json) if self.faces_json else [],
        }
