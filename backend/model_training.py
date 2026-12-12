"""
Technology : Scikit-learn (training workflow) + Pandas/NumPy
File       : backend/model_training.py
Purpose    : Train the emotion SVM on FER-2013 and save it.

Run:  python -m backend.model_training
Options:
  --model auto|linear|rbf   auto = train both and keep the better validation accuracy
  --max-train-samples N     use only N training images (faster, for quick tests)
  --dataset PATH            dataset folder (default: dataset/)
  --output PATH             where to save the model (default: models/emotion_model.pkl)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from backend.data_preprocessing import make_splits
from backend.dataset_loader import (DEFAULT_DATASET_DIR, PROJECT_ROOT, DatasetError,
                                    load_fer2013, print_report)
from backend.hog_extractor import EXPECTED_FEATURE_LENGTH, extract_hog_batch
from backend.svm_classifier import build_pipeline, evaluate_pipeline, save_model_bundle

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "emotion_model.pkl"


def subsample(images, labels, max_samples, seed=42):
    """Take a random subset (keeps class proportions roughly) for quick experiments."""
    if max_samples is None or max_samples >= len(images):
        return images, labels
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(images))[:max_samples]
    return images[idx], labels[idx]


def train_model(dataset, model_kind="auto", max_train_samples=None, output_path=DEFAULT_MODEL_PATH,
                verbose=True):
    """
    Full training workflow. Returns the report dictionary (also saved as JSON next to the model).

    Steps: split -> HOG features -> fit scaler+SVM on TRAIN only -> evaluate on validation
    -> choose best model -> evaluate ONCE on the official test set -> save.
    """
    log = print if verbose else (lambda *a, **k: None)
    splits = make_splits(dataset)
    x_train, y_train = subsample(splits["x_train"], splits["y_train"], max_train_samples)
    log(f"Train: {len(x_train)} | Validation: {len(splits['x_val'])} ({splits['val_source']}) | "
        f"Test: {0 if splits['x_test'] is None else len(splits['x_test'])}")

    log("Extracting HOG features...")
    f_train = extract_hog_batch(x_train)
    f_val = extract_hog_batch(splits["x_val"])
    assert f_train.shape[1] == EXPECTED_FEATURE_LENGTH

    kinds = ["linear", "rbf"] if model_kind == "auto" else [model_kind]
    candidates = {}
    for kind in kinds:
        log(f"Training {kind} SVM (this can take a while)...")
        started = time.time()
        pipeline = build_pipeline(kind)
        pipeline.fit(f_train, y_train)
        val_metrics = evaluate_pipeline(pipeline, f_val, splits["y_val"])
        val_metrics["train_seconds"] = round(time.time() - started, 1)
        candidates[kind] = (pipeline, val_metrics)
        log(f"  {kind}: validation accuracy = {val_metrics['accuracy']:.4f}")

    best_kind = max(candidates, key=lambda k: candidates[k][1]["accuracy"])
    best_pipeline, best_val = candidates[best_kind]

    test_metrics = None
    if splits["x_test"] is not None:
        f_test = extract_hog_batch(splits["x_test"])
        test_metrics = evaluate_pipeline(best_pipeline, f_test, splits["y_test"])

    report = {
        "chosen_model": best_kind,
        "validation_source": splits["val_source"],
        "train_samples": int(len(x_train)),
        "validation": best_val,
        "all_validation_accuracies": {k: v[1]["accuracy"] for k, v in candidates.items()},
        "test": test_metrics,
        "feature_length": EXPECTED_FEATURE_LENGTH,
    }
    metadata = {k: report[k] for k in ("chosen_model", "validation_source", "train_samples")}
    metadata["validation_accuracy"] = best_val["accuracy"]
    metadata["test_accuracy"] = None if test_metrics is None else test_metrics["accuracy"]
    save_model_bundle(best_pipeline, output_path, metadata)

    report_path = Path(output_path).with_name("training_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log(f"\nChosen model: {best_kind}")
    log("--- Validation report ---\n" + best_val["classification_report"])
    if test_metrics:
        log("--- Official test report ---\n" + test_metrics["classification_report"])
    log(f"Model saved to: {output_path}\nReport saved to: {report_path}")
    return report


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train the FER-2013 HOG+SVM model.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--model", default="auto", choices=["auto", "linear", "rbf"])
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()
    try:
        dataset = load_fer2013(args.dataset)
    except DatasetError as error:
        print(f"\nERROR: {error}")
        raise SystemExit(1)
    print_report(dataset.report)
    train_model(dataset, args.model, args.max_train_samples, args.output)


if __name__ == "__main__":
    main()
