"""Tests for image preprocessing (OpenCV/NumPy) and HOG feature extraction."""

import numpy as np
import pytest

from backend.data_preprocessing import preprocess_face_image
from backend.hog_extractor import EXPECTED_FEATURE_LENGTH, extract_hog_batch, extract_hog_features
from tests.helpers import make_image


def test_preprocess_output_shape_and_range():
    out = preprocess_face_image(make_image(2))
    assert out.shape == (48, 48) and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_preprocess_accepts_color_and_other_sizes():
    big = np.random.randint(0, 255, (200, 150, 3), dtype=np.uint8)
    assert preprocess_face_image(big).shape == (48, 48)


def test_preprocess_rejects_empty_input():
    with pytest.raises(ValueError):
        preprocess_face_image(None)
    with pytest.raises(ValueError):
        preprocess_face_image(np.array([]))


def test_hog_length_is_fixed():
    assert extract_hog_features(make_image(1)).shape == (EXPECTED_FEATURE_LENGTH,)


def test_hog_is_deterministic_and_same_for_gray_and_bgr():
    gray = make_image(4)
    bgr = np.stack([gray, gray, gray], axis=2)
    assert np.allclose(extract_hog_features(gray), extract_hog_features(gray))
    assert np.allclose(extract_hog_features(gray), extract_hog_features(bgr), atol=1e-4)


def test_hog_batch_shape():
    batch = extract_hog_batch([make_image(i) for i in range(5)])
    assert batch.shape == (5, EXPECTED_FEATURE_LENGTH)
