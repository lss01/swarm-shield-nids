from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pyswarms as ps

from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from sklearn.utils import check_random_state

from preprocessing import build_train_test, CLASS_ORDER


RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"


# ============================================================
# 1. Utility: stratified subset for PSO search only
# ============================================================
def make_stratified_subset(X, y, size=10000, random_state=42):
    """
    Create a smaller stratified subset for PSO search.
    Final SVM will still train on the full 125k training set.
    """
    rng = check_random_state(random_state)
    y = np.asarray(y)

    if size is None or size >= len(y):
        return X, y

    selected_idx = []

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        cls_ratio = len(cls_idx) / len(y)
        cls_size = max(1, int(size * cls_ratio))

        cls_size = min(cls_size, len(cls_idx))
        chosen = rng.choice(cls_idx, cls_size, replace=False)
        selected_idx.extend(chosen)

    selected_idx = np.array(selected_idx)

    if len(selected_idx) > size:
        selected_idx = rng.choice(selected_idx, size, replace=False)

    rng.shuffle(selected_idx)

    return X[selected_idx], y[selected_idx]


# ============================================================
# 2. Fitness function for PSO
# ============================================================
def fitness_func(params, X, y):
    """
    Each particle represents:
        params[i, 0] = C
        params[i, 1] = gamma

    PSO minimizes cost, so this function returns negative macro F1.

    Note:
    class_weight is intentionally NOT used here so that PSO-SVM uses
    the same imbalance setting as the baseline SVM.
    """
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    costs = []

    for i in range(params.shape[0]):
        C = float(params[i, 0])
        gamma = float(params[i, 1])

        model = SVC(
            kernel="rbf",
            C=C,
            gamma=gamma,
            decision_function_shape="ovr",
            random_state=RANDOM_STATE,
            tol=1e-2,
            cache_size=2000,
        )

        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
        )

        mean_f1 = scores.mean()
        costs.append(-mean_f1)

    return np.array(costs)


# ============================================================
# 3. PSO optimization
# ============================================================
def optimize_svm_with_pso(X_train, y_train):
    """
    Tune SVM hyperparameters C and gamma using Particle Swarm Optimization.
    """
    print("\nStarting PSO optimization...")
    start_time = time.time()

    np.random.seed(RANDOM_STATE)

    bounds = (
    np.array([0.01, 0.0001]),
    np.array([10.0, 0.01]),
)

    optimizer = ps.single.GlobalBestPSO(
        n_particles=10,
        dimensions=2,
        options={
            "c1": 0.5,
            "c2": 0.3,
            "w": 0.9,
        },
        bounds=bounds,
    )

    best_cost, best_pos = optimizer.optimize(
        fitness_func,
        iters=10,
        X=X_train,
        y=y_train,
        verbose=True,
    )

    best_params = {
        "C": float(best_pos[0]),
        "gamma": float(best_pos[1]),
    }

    best_cv_f1 = float(-best_cost)
    optimization_time = time.time() - start_time

    print("\nPSO completed.")
    print(f"Best CV Macro F1 : {best_cv_f1:.4f}")
    print(f"Best C           : {best_params['C']:.6f}")
    print(f"Best gamma       : {best_params['gamma']:.6f}")
    print(f"Optimization time: {optimization_time:.2f} seconds")

    return best_params, best_cv_f1, optimization_time


# ============================================================
# 4. ROC-AUC calculation
# ============================================================
def macro_ovr_auc(model, X_test, y_test):
    """
    Correct multiclass ROC-AUC calculation using decision_function.
    """
    try:
        scores = model.decision_function(X_test)
        classes = list(model.classes_)

        y_bin = label_binarize(y_test, classes=classes)

        aucs = []

        for i in range(len(classes)):
            if y_bin[:, i].sum() == 0:
                continue

            auc = roc_auc_score(y_bin[:, i], scores[:, i])
            aucs.append(float(auc))

        if len(aucs) == 0:
            return None

        return float(np.mean(aucs))

    except Exception as e:
        print(f"ROC-AUC calculation failed: {e}")
        return None


# ============================================================
# 5. Evaluation
# ============================================================
def evaluate_model(model, X_test, y_test):
    """
    Compute accuracy, macro precision, macro recall, macro F1,
    ROC-AUC, per-class metrics, and confusion matrix.
    """
    y_pred = model.predict(X_test)

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=CLASS_ORDER,
    )

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "f1_macro": float(report["macro avg"]["f1-score"]),
        "roc_auc_ovr": macro_ovr_auc(model, X_test, y_test),
        "per_class": {
            cls: {k: float(v) for k, v in report[cls].items()}
            for cls in CLASS_ORDER
            if cls in report
        },
        "confusion_matrix": cm.tolist(),
        "labels": list(CLASS_ORDER),
    }

    return metrics


# ============================================================
# 6. Save results
# ============================================================
def save_results(metrics, model_name="pso_svm"):
    """
    Save metrics JSON and confusion matrix PNG.
    """
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = METRICS_DIR / f"{model_name}.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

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
        ax.set_title("PSO-SVM Confusion Matrix")

        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"{model_name}_cm.png", dpi=150)
        plt.close(fig)

    except Exception as e:
        print(f"Confusion matrix image not saved: {e}")

    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved confusion matrix to: {FIGURES_DIR / f'{model_name}_cm.png'}")


# ============================================================
# 7. Train final PSO-SVM
# ============================================================
def train_final_svm(X_train, y_train, best_params):
    """
    Train final SVM using the optimized C and gamma.

    Important:
    Final model trains on the full training set, not the PSO subset.
    class_weight is intentionally NOT used to keep comparison fair
    with the baseline SVM.
    """
    print("\nTraining final PSO-SVM on full training set...")

    model = SVC(
        kernel="rbf",
        C=best_params["C"],
        gamma=best_params["gamma"],
        decision_function_shape="ovr",
        probability=False,
        random_state=RANDOM_STATE,
        tol=1e-2,
        cache_size=2000,
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    print(f"Final SVM training completed in {training_time:.2f} seconds.")

    return model, training_time


# ============================================================
# 8. Main
# ============================================================
def main():
    print("Loading dataset...")

    X_train, X_test, y_train, y_test, feature_names = build_train_test(
        DATA_DIR / "KDDTrain+.txt",
        DATA_DIR / "KDDTest+.txt",
    )

    print(f"Train shape: {X_train.shape}")
    print(f"Test shape : {X_test.shape}")
    print(f"Features   : {len(feature_names)}")

    X_pso, y_pso = make_stratified_subset(
        X_train,
        y_train,
        size=10000,
        random_state=RANDOM_STATE,
    )

    print(f"PSO search subset: {X_pso.shape}")
    print("Final SVM will train on full training set.")

    best_params, best_cv_f1, optimization_time = optimize_svm_with_pso(
        X_pso,
        y_pso,
    )

    final_model, training_time = train_final_svm(
        X_train,
        y_train,
        best_params,
    )

    print("\nEvaluating final PSO-SVM...")
    metrics = evaluate_model(final_model, X_test, y_test)

    metrics["model"] = "PSO-SVM"

    metrics["best_params"] = best_params

    metrics["search_bounds"] = {
        "C": [0.01, 10.0],
        "gamma": [0.0001, 0.01]
    }

    metrics["best_cv_f1_macro"] = best_cv_f1

    metrics["optimization_time_seconds"] = float(optimization_time)
    metrics["training_time_seconds"] = float(training_time)
    metrics["pso_subset_size"] = int(len(y_pso))
    metrics["final_training_size"] = int(len(y_train))
    metrics["class_weight"] = None
    metrics["svm_tol"] = 1e-2
    metrics["svm_cache_size"] = 2000

    print("\n=== FINAL PSO-SVM RESULTS ===")
    print(f"Accuracy        : {metrics['accuracy']:.4f}")
    print(f"Macro Precision : {metrics['precision_macro']:.4f}")
    print(f"Macro Recall    : {metrics['recall_macro']:.4f}")
    print(f"Macro F1-score  : {metrics['f1_macro']:.4f}")
    print(f"ROC-AUC OVR     : {metrics['roc_auc_ovr']}")
    print(f"Best C          : {best_params['C']:.6f}")
    print(f"Best gamma      : {best_params['gamma']:.6f}")
    print(f"Final train size: {len(y_train)}")

    save_results(metrics, "pso_svm")


if __name__ == "__main__":
    main()