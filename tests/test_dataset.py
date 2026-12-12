"""Tests for dataset loading (Pandas/NumPy) and splitting. No real dataset is needed."""

import cv2
import numpy as np
import pytest

from backend.data_preprocessing import make_splits
from backend.dataset_loader import DatasetError, load_csv_dataset, load_fer2013, load_folder_dataset
from tests.helpers import make_dataset, make_image, pixel_string, write_csv


def test_missing_dataset_gives_clear_error(tmp_path):
    with pytest.raises(DatasetError) as error:
        load_fer2013(tmp_path)
    assert "fer2013" in str(error.value).lower()


def test_valid_csv_loads_with_correct_shape(tmp_path):
    rows = [(i % 7, pixel_string(make_image(i % 7, i)), "Training") for i in range(14)]
    write_csv(tmp_path / "fer2013.csv", rows)
    ds = load_fer2013(tmp_path)
    assert ds.images.shape == (14, 48, 48)
    assert ds.report["invalid_rows"] == 0
    assert ds.report["valid_images"] == 14


def test_invalid_rows_are_detected_and_skipped(tmp_path):
    good = pixel_string(make_image(1))
    rows = [(1, good, "Training"), (9, good, "Training"),          # bad label
            (2, "1 2 3", "Training"),                              # wrong pixel count
            (3, " ".join(["999"] * 2304), "Training"),             # value > 255
            (4, "a " * 2304, "Training")]                          # not numbers
    write_csv(tmp_path / "fer2013.csv", rows)
    ds = load_csv_dataset(tmp_path / "fer2013.csv")
    assert ds.report["valid_images"] == 1
    assert ds.report["invalid_rows"] == 4


def test_missing_columns_raise(tmp_path):
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(DatasetError):
        load_csv_dataset(tmp_path / "bad.csv")


def test_folder_format_loads(tmp_path):
    for split, usage_count in (("train", 2), ("test", 1)):
        for name, label in (("happy", 3), ("sad", 4)):
            folder = tmp_path / split / name
            folder.mkdir(parents=True)
            for i in range(usage_count):
                cv2.imwrite(str(folder / f"{i}.png"), make_image(label, i))
    ds = load_folder_dataset(tmp_path)
    assert ds.images.shape == (6, 48, 48)
    assert set(ds.labels.tolist()) == {3, 4}
    assert set(ds.usages.tolist()) == {"Training", "PrivateTest"}


def test_splits_have_no_leakage():
    ds = make_dataset(per_class=10)
    s = make_splits(ds)
    assert len(s["x_train"]) == 70 and len(s["x_val"]) == 21 and len(s["x_test"]) == 21
    assert s["val_source"] == "PublicTest"


def test_split_without_publictest_uses_part_of_training():
    ds = make_dataset(per_class=10)
    keep = ds.usages != "PublicTest"
    ds.images, ds.labels, ds.usages = ds.images[keep], ds.labels[keep], ds.usages[keep]
    s = make_splits(ds)
    assert len(s["x_train"]) + len(s["x_val"]) == 70
    assert len(s["x_test"]) == 21
