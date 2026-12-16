"""
Technology : HOG (Histogram of Oriented Gradients) in pure NumPy
File       : backend/hog_extractor.py
Purpose    : Turn a face image into a HOG feature vector matching scikit-image L2-Hys HOG.

The SAME function is used for training, validation, webcam and browser images.
Feature length for a 48x48 image: 5 x 5 blocks x (2x2 cells) x 9 orientations = 900.
"""

import numpy as np

from backend.data_preprocessing import preprocess_face_image

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
EXPECTED_FEATURE_LENGTH = 900


def _compute_hog_l2_hys(
    image,
    orientations=HOG_ORIENTATIONS,
    pixels_per_cell=HOG_PIXELS_PER_CELL,
    cells_per_block=HOG_CELLS_PER_BLOCK,
    eps=1e-5,
):
    """Compute HOG descriptor with L2-Hys block normalization (matching scikit-image)."""
    img = np.asarray(image, dtype=np.float64)
    g_row = np.zeros_like(img)
    g_row[1:-1, :] = img[2:, :] - img[:-2, :]
    g_col = np.zeros_like(img)
    g_col[:, 1:-1] = img[:, 2:] - img[:, :-2]

    s_row, s_col = img.shape
    c_row, c_col = pixels_per_cell
    b_row, b_col = cells_per_block
    n_cells_row = s_row // c_row
    n_cells_col = s_col // c_col

    magnitude = np.hypot(g_col, g_row)
    orientation = np.rad2deg(np.arctan2(g_row, g_col)) % 180.0
    step = 180.0 / orientations

    hist = np.zeros((n_cells_row, n_cells_col, orientations), dtype=np.float64)
    for i in range(orientations):
        o_start = step * i
        o_end = step * (i + 1)
        mask = (orientation >= o_start) & (orientation < o_end)
        masked_mag = np.where(mask, magnitude, 0.0)
        cell_view = masked_mag[: n_cells_row * c_row, : n_cells_col * c_col].reshape(
            n_cells_row, c_row, n_cells_col, c_col
        )
        hist[:, :, i] = cell_view.mean(axis=(1, 3))

    n_blocks_row = n_cells_row - b_row + 1
    n_blocks_col = n_cells_col - b_col + 1
    if n_blocks_row <= 0 or n_blocks_col <= 0:
        raise ValueError("Input image is too small for the configured HOG cell/block sizes.")

    out = np.zeros((n_blocks_row, n_blocks_col, b_row, b_col, orientations), dtype=np.float64)
    for r in range(n_blocks_row):
        for c in range(n_blocks_col):
            block = hist[r : r + b_row, c : c + b_col, :]
            normed = block / np.sqrt(np.sum(block ** 2) + eps ** 2)
            normed = np.minimum(normed, 0.2)
            out[r, c, :] = normed / np.sqrt(np.sum(normed ** 2) + eps ** 2)
    return out.ravel().astype(np.float32)


def extract_hog_from_preprocessed(preprocessed_image):
    """Compute HOG features from an already preprocessed 48x48 float image."""
    return _compute_hog_l2_hys(preprocessed_image)


def extract_hog_features(image):
    """Preprocess any face image and return its 1D HOG feature vector."""
    return extract_hog_from_preprocessed(preprocess_face_image(image))


def extract_hog_batch(images):
    """Extract HOG features for many images. Returns array (N, 900)."""
    if len(images) == 0:
        return np.empty((0, EXPECTED_FEATURE_LENGTH), dtype=np.float32)
    return np.stack([extract_hog_features(img) for img in images])
