"""
Technology : Joblib (model loading)
File       : backend/model_loader.py
Purpose    : Load the trained model file safely and cache it in memory.

Security note: Joblib/pickle files can run code when loaded. Only load model files
that you trained yourself.
"""

import os
from pathlib import Path

import joblib

from backend.dataset_loader import PROJECT_ROOT

_cached_bundle = None
_cached_path = None


class ModelNotFoundError(Exception):
    """Raised when the model file does not exist or is invalid."""


def get_model_path(path=None):
    """Return the model path from argument, MODEL_PATH env variable, or the default."""
    chosen = path or os.environ.get("MODEL_PATH") or "models/emotion_model.pkl"
    chosen = Path(chosen)
    return chosen if chosen.is_absolute() else PROJECT_ROOT / chosen


def load_model(path=None, force_reload=False):
    """
    Load the model bundle {"pipeline", "labels", "metadata"}.

    Raises ModelNotFoundError with a helpful message if the file is missing or broken.
    """
    global _cached_bundle, _cached_path
    model_path = get_model_path(path)
    if not force_reload and _cached_bundle is not None and _cached_path == model_path:
        return _cached_bundle
    if not model_path.is_file():
        raise ModelNotFoundError(
            f"Trained model not found at {model_path}. "
            "Train it first with: python -m backend.model_training"
        )
    try:
        bundle = joblib.load(model_path)
    except Exception as exc:
        raise ModelNotFoundError(f"Model file could not be loaded: {exc}") from exc
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "labels" not in bundle:
        raise ModelNotFoundError("Model file has an unexpected format. Please retrain the model.")
    _cached_bundle, _cached_path = bundle, model_path
    return bundle


def is_model_loaded(path=None):
    """Return True if the model can be loaded (used by the health endpoint)."""
    try:
        load_model(path)
        return True
    except ModelNotFoundError:
        return False


def clear_model_cache():
    """Forget the cached model (used by tests)."""
    global _cached_bundle, _cached_path
    _cached_bundle, _cached_path = None, None
