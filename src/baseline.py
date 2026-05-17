"""Baseline SVM and MLP on NSL-KDD (default hyperparameters).

These results form the comparison floor for PSO-SVM and GA-MLP.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from preprocessing import build_train_test


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def train_svm(X_train: np.ndarray, y_train: np.ndarray):
    """Fit a default-parameter SVC (RBF kernel, C=1.0, gamma='scale')."""
    # TODO: from sklearn.svm import SVC; fit and return
    raise NotImplementedError


def train_mlp(X_train: np.ndarray, y_train: np.ndarray):
    """Fit a default-parameter MLPClassifier (one hidden layer, 100 units)."""
    # TODO: from sklearn.neural_network import MLPClassifier; fit and return
    raise NotImplementedError


def evaluate(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Return accuracy, precision, recall, F1 (macro), and confusion matrix."""
    # TODO: sklearn.metrics — accuracy_score, classification_report(output_dict=True),
    # confusion_matrix. For ROC-AUC use one-vs-rest with predict_proba.
    raise NotImplementedError


def save_results(metrics: dict, model_name: str) -> None:
    """Write metrics to results/metrics/<name>.json and confusion fig to figures/."""
    # TODO: json.dump metrics; matplotlib/seaborn heatmap for the confusion matrix
    raise NotImplementedError


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    X_train, X_test, y_train, y_test, _ = build_train_test(
        data_dir / "KDDTrain+.txt",
        data_dir / "KDDTest+.txt",
    )

    svm = train_svm(X_train, y_train)
    save_results(evaluate(svm, X_test, y_test), "baseline_svm")

    mlp = train_mlp(X_train, y_train)
    save_results(evaluate(mlp, X_test, y_test), "baseline_mlp")
