"""Baseline SVM and MLP on NSL-KDD (default hyperparameters).

These results form the comparison floor for PSO-SVM and GA-MLP.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC

from preprocessing import CLASS_ORDER, build_train_test


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"


def train_svm(X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42) -> SVC:
    """Fit a default-parameter SVC (RBF kernel, C=1.0, gamma='scale').

    On the full NSL-KDD train set (~126k rows) RBF-SVC can take 10-30+ minutes;
    that long tail is part of what motivates PSO tuning.
    """
    model = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        decision_function_shape="ovr",
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_mlp(
    X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42
) -> MLPClassifier:
    """Fit a default-parameter MLPClassifier (one hidden layer of 100 units)."""
    model = MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=200,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def _macro_ovr_auc(model, X_test: np.ndarray, y_test: np.ndarray) -> float | None:
    """Macro-averaged one-vs-rest ROC-AUC.

    Works with either predict_proba or decision_function, and skips classes
    absent from y_test or from model.classes_ (which happens when the training
    subsample misses a rare class like U2R).
    """
    try:
        scores = model.predict_proba(X_test) if hasattr(model, "predict_proba") else model.decision_function(X_test)
    except AttributeError:
        return None

    classes = list(model.classes_)
    y_bin = label_binarize(y_test, classes=classes)
    if y_bin.shape[1] == 1:  # binary edge case
        y_bin = np.hstack([1 - y_bin, y_bin])

    aucs: list[float] = []
    for i in range(len(classes)):
        if y_bin[:, i].sum() == 0:
            continue
        aucs.append(float(roc_auc_score(y_bin[:, i], scores[:, i])))
    return float(np.mean(aucs)) if aucs else None


def evaluate(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Return accuracy, macro precision/recall/F1, per-class metrics, ROC-AUC, CM."""
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)

    roc_auc = _macro_ovr_auc(model, X_test, y_test)

    return {
        "accuracy": float(accuracy),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "f1_macro": float(report["macro avg"]["f1-score"]),
        "roc_auc_ovr": roc_auc,
        "per_class": {
            cls: {k: float(v) for k, v in report[cls].items()}
            for cls in CLASS_ORDER if cls in report
        },
        "confusion_matrix": cm.tolist(),
        "labels": list(CLASS_ORDER),
    }


def save_results(metrics: dict, model_name: str) -> None:
    """Write metrics JSON to results/metrics/ and a confusion-matrix PNG to results/figures/."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = METRICS_DIR / f"{model_name}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm = np.array(metrics["confusion_matrix"])
    labels = metrics["labels"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{model_name} — confusion matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{model_name}_cm.png", dpi=150)
    plt.close(fig)

    print(
        f"  {model_name}: acc={metrics['accuracy']:.4f} "
        f"f1_macro={metrics['f1_macro']:.4f} "
        f"roc_auc={metrics['roc_auc_ovr']}"
    )
    print(f"  saved {metrics_path.name} and {model_name}_cm.png")


def _run(name: str, fit_fn, X_train, y_train, X_test, y_test) -> None:
    print(f"\n[{name}] training ...")
    t0 = time.time()
    model = fit_fn(X_train, y_train)
    print(f"[{name}] trained in {time.time() - t0:.1f}s, evaluating ...")
    metrics = evaluate(model, X_test, y_test)
    save_results(metrics, name)


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    X_train, X_test, y_train, y_test, _ = build_train_test(
        data_dir / "KDDTrain+.txt",
        data_dir / "KDDTest+.txt",
    )

    _run("baseline_mlp", train_mlp, X_train, y_train, X_test, y_test)
    _run("baseline_svm", train_svm, X_train, y_train, X_test, y_test)
