"""
Technology : NumPy + OpenCV + Scikit-learn (preprocessing)
File       : backend/data_preprocessing.py
Purpose    : Prepare images for feature extraction and split the data without leakage.

The function preprocess_face_image() is used for training images, validation images,
webcam frames and browser uploads, so the model always sees the same kind of input.
"""

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from backend.dataset_loader import EMOTION_LABELS, IMAGE_SIZE


def preprocess_face_image(image):
    """
    Convert any face image into a normalized 48x48 grayscale float32 array in [0, 1].

    Steps: grayscale -> resize 48x48 -> histogram equalization (lighting) -> /255.
    Accepts a 2D (gray) or 3D (BGR/BGRA) uint8 NumPy array.
    Raises ValueError for empty or unsupported input.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image is empty or not a NumPy array.")
    if image.ndim == 3:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 1:
            image = image[:, :, 0]
        else:
            raise ValueError(f"Unsupported number of channels: {image.shape[2]}")
    elif image.ndim != 2:
        raise ValueError(f"Unsupported image dimensions: {image.ndim}")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    image = cv2.equalizeHist(image)
    return image.astype(np.float32) / 255.0


def preprocess_batch(images):
    """Apply preprocess_face_image to many images. Returns array (N, 48, 48)."""
    return np.stack([preprocess_face_image(img) for img in images]).astype(np.float32)


def remove_invalid_samples(images, labels):
    """Drop samples with a bad label, NaN pixels or wrong shape. Returns (images, labels)."""
    images = np.asarray(images)
    labels = np.asarray(labels)
    keep = np.isin(labels, list(EMOTION_LABELS.keys()))
    keep &= np.array([img.shape == (IMAGE_SIZE, IMAGE_SIZE) for img in images])
    keep &= ~np.array([np.isnan(img.astype(np.float32)).any() for img in images])
    return images[keep], labels[keep]


def make_splits(dataset, val_fraction=0.1, random_state=42):
    """
    Create train / validation / test splits from a FerDataset.

    * Training rows are the only data used to fit the scaler and the classifier.
    * CSV format: PublicTest -> validation, PrivateTest -> final test.
    * Folder format (no PublicTest): validation is a stratified part of the training data,
      and the official test folder is used only for the final test.
    * The test set is never used for training or model selection.
    Returns a dictionary with raw uint8 images (preprocessing happens later).
    """
    usages = np.asarray(dataset.usages)
    train_mask = usages == "Training"
    if not train_mask.any():
        raise ValueError("No 'Training' samples found in the dataset.")
    x_train, y_train = dataset.images[train_mask], dataset.labels[train_mask]

    val_mask = usages == "PublicTest"
    if val_mask.any():
        x_val, y_val = dataset.images[val_mask], dataset.labels[val_mask]
        val_source = "PublicTest"
    else:
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train, test_size=val_fraction,
            stratify=y_train, random_state=random_state,
        )
        val_source = f"{int(val_fraction * 100)}% stratified split of Training"

    test_mask = usages == "PrivateTest"
    x_test = dataset.images[test_mask] if test_mask.any() else None
    y_test = dataset.labels[test_mask] if test_mask.any() else None

    x_train, y_train = remove_invalid_samples(x_train, y_train)
    return {
        "x_train": x_train, "y_train": y_train,
        "x_val": x_val, "y_val": y_val,
        "x_test": x_test, "y_test": y_test,
        "val_source": val_source,
    }
