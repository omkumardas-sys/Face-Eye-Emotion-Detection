"""
Technology : HOG (Histogram of Oriented Gradients) via scikit-image
File       : backend/hog_extractor.py
Purpose    : Turn a face image into a HOG feature vector.

The SAME function is used for training, validation, webcam and browser images.
Feature length for a 48x48 image: 5 x 5 blocks x (2x2 cells) x 9 orientations = 900.
"""

import numpy as np
from skimage.feature import hog

from backend.data_preprocessing import preprocess_face_image

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
EXPECTED_FEATURE_LENGTH = 900


def extract_hog_from_preprocessed(preprocessed_image):
    """Compute HOG features from an already preprocessed 48x48 float image."""
    return hog(
        preprocessed_image,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        feature_vector=True,
    ).astype(np.float32)


def extract_hog_features(image):
    """Preprocess any face image and return its 1D HOG feature vector."""
    return extract_hog_from_preprocessed(preprocess_face_image(image))


def extract_hog_batch(images):
    """Extract HOG features for many images. Returns array (N, 900)."""
    if len(images) == 0:
        return np.empty((0, EXPECTED_FEATURE_LENGTH), dtype=np.float32)
    return np.stack([extract_hog_features(img) for img in images])
