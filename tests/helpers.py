"""Test helpers: small SYNTHETIC images used only by automated tests (not real FER-2013 data)."""

import numpy as np
import pandas as pd

from backend.dataset_loader import FerDataset


def make_image(label, seed=0):
    """Create a 48x48 image whose bright stripe position depends on the label."""
    rng = np.random.RandomState(seed)
    img = rng.randint(0, 60, (48, 48)).astype(np.uint8)
    start = 6 * label
    img[start:start + 5, :] = 220
    return img


def make_dataset(per_class=12):
    """Return a FerDataset with Training / PublicTest / PrivateTest rows (synthetic)."""
    images, labels, usages = [], [], []
    for usage, count in (("Training", per_class), ("PublicTest", 3), ("PrivateTest", 3)):
        for label in range(7):
            for i in range(count):
                images.append(make_image(label, seed=label * 100 + i + len(images)))
                labels.append(label)
                usages.append(usage)
    return FerDataset(np.stack(images), np.array(labels), np.array(usages, dtype=object), "csv")


def write_csv(path, rows):
    """Write rows [(emotion, pixel_string, usage)] to a FER-style CSV file."""
    pd.DataFrame(rows, columns=["emotion", "pixels", "Usage"]).to_csv(path, index=False)


def pixel_string(img):
    """Convert a 48x48 image to a FER-2013 pixel string."""
    return " ".join(str(int(v)) for v in img.flatten())
