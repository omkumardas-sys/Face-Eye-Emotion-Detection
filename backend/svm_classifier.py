"""
Technology : Scikit-learn (SVM, StandardScaler, Pipeline) + Joblib
File       : backend/svm_classifier.py
Purpose    : Build, evaluate and save the SVM classification pipeline.

Pipeline = StandardScaler -> SVM.  Because the scaler is INSIDE the pipeline, it is
fitted only on training data and automatically applied during prediction.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from backend.dataset_loader import EMOTION_LABELS


def build_pipeline(kind="linear", c=0.01):
    """
    Create an untrained pipeline.

    kind="linear": LinearSVC (fast, good for 900 HOG features)
    kind="rbf"   : SVC with RBF kernel (often more accurate but slower)
    Both use class_weight="balanced" because FER-2013 classes are imbalanced
    (for example, "Disgust" has very few images).
    """
    if kind == "linear":
        svm = LinearSVC(C=c, class_weight="balanced", max_iter=300, tol=1e-3, dual=False)
    elif kind == "rbf":
        svm = SVC(kernel="rbf", C=c, gamma="scale", class_weight="balanced")
    else:
        raise ValueError(f"Unknown SVM kind: {kind}")
    return Pipeline([("scaler", StandardScaler()), ("svm", svm)])


def evaluate_pipeline(pipeline, features, labels):
    """
    Evaluate a trained pipeline. Returns a dict with accuracy, macro precision/recall/F1,
    confusion matrix and a text classification report. Nothing here is estimated or invented.
    """
    predictions = pipeline.predict(features)
    class_ids = sorted(EMOTION_LABELS.keys())
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=class_ids, average="macro", zero_division=0
    )
    return {
        "samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=class_ids).tolist(),
        "classification_report": classification_report(
            labels, predictions, labels=class_ids,
            target_names=[EMOTION_LABELS[i] for i in class_ids], zero_division=0,
        ),
    }


def save_model_bundle(pipeline, path, metadata=None):
    """Save pipeline + label map + metadata in one file with Joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "labels": dict(EMOTION_LABELS),
        "metadata": metadata or {},
    }
    joblib.dump(bundle, path)
    return path
