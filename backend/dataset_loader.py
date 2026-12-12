"""
Technology : Pandas + NumPy (dataset loading)
File       : backend/dataset_loader.py
Purpose    : Load the FER-2013 dataset, validate it, and convert it into NumPy arrays.

Supported formats
1. Original FER-2013 CSV  -> dataset/fer2013.csv  (columns: emotion, pixels, Usage)
2. Kaggle folder format   -> dataset/train/<emotion>/*.png  and dataset/test/<emotion>/*.png
   (this is the format of https://www.kaggle.com/datasets/msambare/fer2013)

Folder names must be: angry, disgust, fear, happy, sad, surprise, neutral.
To adapt the loader to another folder layout, change FOLDER_SPLITS below.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"

IMAGE_SIZE = 48
NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE  # 2304

# FER-2013 label mapping (official order)
EMOTION_LABELS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}
LABEL_NAME_TO_ID = {name.lower(): idx for idx, name in EMOTION_LABELS.items()}

# folder name -> Usage name used inside this project
FOLDER_SPLITS = {"train": "Training", "test": "PrivateTest"}

REQUIRED_COLUMNS = ["emotion", "pixels"]


class DatasetError(Exception):
    """Raised when the dataset is missing or has a wrong format."""


@dataclass
class FerDataset:
    """Container for the loaded dataset."""
    images: np.ndarray            # shape (N, 48, 48), dtype uint8
    labels: np.ndarray            # shape (N,), dtype int
    usages: np.ndarray            # shape (N,), values: Training / PublicTest / PrivateTest
    source_format: str            # "csv" or "folders"
    report: dict = field(default_factory=dict)


def missing_dataset_message(dataset_dir=DEFAULT_DATASET_DIR):
    """Return a clear message explaining where the dataset must be placed."""
    return (
        f"FER-2013 dataset not found in: {dataset_dir}\n"
        "Download it from https://www.kaggle.com/datasets/msambare/fer2013 and place it as either:\n"
        "  (a) dataset/fer2013.csv   (original CSV with columns emotion, pixels, Usage)\n"
        "  (b) dataset/train/<emotion>/*.png and dataset/test/<emotion>/*.png (Kaggle folder format)"
    )


def pixel_string_to_array(pixel_string):
    """
    Convert a string such as '70 80 90 ...' into a 48x48 uint8 NumPy array.

    Returns None if the string is invalid (wrong count, non-numbers, values outside 0-255).
    """
    try:
        values = np.array(str(pixel_string).split(), dtype=np.int64)
    except ValueError:
        return None
    if values.size != NUM_PIXELS or values.min() < 0 or values.max() > 255:
        return None
    return values.astype(np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE)


def check_required_columns(df):
    """Raise DatasetError when required columns are missing from the CSV."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError(
            f"CSV is missing required column(s): {missing}. Found columns: {list(df.columns)}"
        )


def load_csv_dataset(csv_path):
    """Load the original FER-2013 CSV and validate every row."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise DatasetError(missing_dataset_message(csv_path.parent))
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:  # unreadable or corrupt file
        raise DatasetError(f"Could not read CSV file {csv_path}: {exc}") from exc

    check_required_columns(df)
    total_rows = len(df)
    if "Usage" not in df.columns:
        df["Usage"] = "Training"  # no split information available

    missing_values = int(df[["emotion", "pixels"]].isna().sum().sum())
    images, labels, usages = [], [], []
    invalid_rows = []
    for idx, (emotion, pixels, usage) in enumerate(zip(df["emotion"], df["pixels"], df["Usage"])):
        if pd.isna(emotion) or pd.isna(pixels):
            invalid_rows.append(idx)
            continue
        try:
            label = int(emotion)
        except (TypeError, ValueError):
            invalid_rows.append(idx)
            continue
        if label not in EMOTION_LABELS:
            invalid_rows.append(idx)
            continue
        image = pixel_string_to_array(pixels)
        if image is None:
            invalid_rows.append(idx)
            continue
        images.append(image)
        labels.append(label)
        usages.append(str(usage))

    if not images:
        raise DatasetError("No valid rows were found in the CSV file.")

    dataset = FerDataset(
        images=np.stack(images),
        labels=np.array(labels, dtype=int),
        usages=np.array(usages, dtype=object),
        source_format="csv",
    )
    dataset.report = build_report(dataset, total_rows, missing_values, invalid_rows)
    return dataset


def load_folder_dataset(dataset_dir):
    """Load the Kaggle folder format (train/<emotion>/*.png, test/<emotion>/*.png)."""
    import cv2  # imported here so CSV users do not need image decoding

    dataset_dir = Path(dataset_dir)
    images, labels, usages = [], [], []
    invalid_rows = []
    total_files = 0
    for folder_name, usage in FOLDER_SPLITS.items():
        split_dir = dataset_dir / folder_name
        if not split_dir.is_dir():
            continue
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label = LABEL_NAME_TO_ID.get(class_dir.name.lower())
            if label is None:
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                    continue
                total_files += 1
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    invalid_rows.append(str(img_path))
                    continue
                if img.shape != (IMAGE_SIZE, IMAGE_SIZE):
                    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
                images.append(img)
                labels.append(label)
                usages.append(usage)

    if not images:
        raise DatasetError(missing_dataset_message(dataset_dir))

    dataset = FerDataset(
        images=np.stack(images).astype(np.uint8),
        labels=np.array(labels, dtype=int),
        usages=np.array(usages, dtype=object),
        source_format="folders",
    )
    dataset.report = build_report(dataset, total_files, 0, invalid_rows)
    return dataset


def build_report(dataset, total_rows, missing_values, invalid_rows):
    """Create a dictionary with dataset information (used for printing and tests)."""
    class_counts = {
        EMOTION_LABELS[k]: int((dataset.labels == k).sum()) for k in EMOTION_LABELS
    }
    usage_counts = pd.Series(dataset.usages).value_counts().to_dict()
    return {
        "format": dataset.source_format,
        "total_rows_in_file": int(total_rows),
        "valid_images": int(len(dataset.images)),
        "invalid_rows": int(len(invalid_rows)),
        "missing_values": int(missing_values),
        "image_shape": tuple(dataset.images.shape[1:]),
        "class_counts": class_counts,
        "usage_counts": {str(k): int(v) for k, v in usage_counts.items()},
    }


def load_fer2013(dataset_dir=DEFAULT_DATASET_DIR):
    """
    Load FER-2013 from a directory. Tries fer2013.csv first, then the folder format.

    Raises DatasetError with a helpful message if nothing is found.
    """
    dataset_dir = Path(dataset_dir)
    csv_path = dataset_dir / "fer2013.csv"
    if csv_path.is_file():
        return load_csv_dataset(csv_path)
    if (dataset_dir / "train").is_dir():
        return load_folder_dataset(dataset_dir)
    raise DatasetError(missing_dataset_message(dataset_dir))


def print_report(report):
    """Print the dataset report in a readable way."""
    print("=== FER-2013 dataset report ===")
    for key, value in report.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    try:
        print_report(load_fer2013().report)
    except DatasetError as error:
        print(error)
