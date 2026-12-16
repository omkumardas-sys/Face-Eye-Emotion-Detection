"""
Technology : Manual Python validation (no Pydantic models)
File       : backend/validation.py
Purpose    : Check uploaded files and read settings from environment variables.

Every check raises ValidationError(status_code, message); the route turns it into JSON.
"""

import os
from pathlib import Path

import cv2
import numpy as np

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
MAX_IMAGE_SIDE = 4000   # pixels, protects memory
MIN_IMAGE_SIDE = 32


class ValidationError(Exception):
    """Input problem. Carries the HTTP status code to return."""

    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def load_env_file(path=None):
    """Read simple KEY=VALUE lines from .env into os.environ (without overriding)."""
    env_path = Path(path) if path else Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def get_max_upload_bytes():
    """Maximum upload size in bytes from MAX_UPLOAD_MB (default 5)."""
    try:
        megabytes = float(os.environ.get("MAX_UPLOAD_MB", "5"))
    except ValueError:
        megabytes = 5.0
    return int(max(0.1, megabytes) * 1024 * 1024)


def detect_image_format(data):
    """Identify JPEG/PNG/WEBP/BMP from the first bytes (the real content, not the file name)."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"BM"):
        return "bmp"
    return None


def validate_upload(content_type, data, max_bytes=None):
    """Validate an uploaded file: not empty, size limit, image type. Returns the format name."""
    max_bytes = max_bytes or get_max_upload_bytes()
    if data is None or len(data) == 0:
        raise ValidationError(400, "Uploaded file is empty.")
    if len(data) > max_bytes:
        raise ValidationError(413, f"File is too large. Maximum size is {max_bytes // (1024 * 1024)} MB.")
    if content_type and content_type.split(";")[0].strip().lower() not in ALLOWED_CONTENT_TYPES:
        raise ValidationError(415, "Unsupported file type. Upload a JPEG, PNG, WEBP or BMP image.")
    image_format = detect_image_format(data)
    if image_format is None:
        raise ValidationError(415, "File content is not a supported image (JPEG, PNG, WEBP, BMP).")
    return image_format


def decode_image(data):
    """Decode image bytes with OpenCV into a BGR array. Raises ValidationError if invalid."""
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValidationError(422, "Image could not be decoded. The file may be corrupt.")
    height, width = image.shape[:2]
    if min(height, width) < MIN_IMAGE_SIDE:
        raise ValidationError(422, f"Image is too small (minimum {MIN_IMAGE_SIDE}px).")
    if max(height, width) > MAX_IMAGE_SIDE:
        raise ValidationError(422, f"Image is too large (maximum {MAX_IMAGE_SIDE}px per side).")
    return image
