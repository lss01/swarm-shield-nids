"""PSO-optimised SVM for NSL-KDD.

Particle Swarm Optimization searches the (C, gamma) hyperparameter space.
Each particle's fitness is the cross-validated F1 (negated, since PSO minimises).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from preprocessing import build_train_test
from baseline import evaluate, save_results

# Search bounds for (C, gamma) — log scale typically works better,
# so consider letting particles move in log10 space and exponentiate.
PSO_BOUNDS = {
    "C":     (1e-2, 1e3),
    "gamma": (1e-4, 1e1),
}

PSO_OPTIONS = {
    "n_particles": 20,
    "iters":       20,
    "c1":          0.5,   # cognitive (personal best)
    "c2":          0.3,   # social    (global best)
    "w":           0.9,   # inertia
}


def fitness(params: np.ndarray, X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Vectorised fitness for a swarm of particles.

    params is shape (n_particles, 2) — columns are [C, gamma].
    Returns a 1-D array of length n_particles (lower = better).
    """
    # TODO: for each particle, fit SVC(C=..., gamma=...) and use
    # sklearn.model_selection.cross_val_score (cv=3 to keep it fast).
    # Return -mean(f1_macro) so PSO minimises toward higher F1.
    raise NotImplementedError


def run_pso(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Run PSO and return the best {C, gamma} found."""
    # TODO: import pyswarms; use GlobalBestPSO with PSO_BOUNDS + PSO_OPTIONS.
    # Wrap fitness so it receives X_train, y_train via closure.
    raise NotImplementedError


def train_optimized_svm(X_train: np.ndarray, y_train: np.ndarray, best_params: dict):
    """Fit final SVM on full training set using PSO-selected hyperparameters."""
    # TODO: SVC(C=best_params["C"], gamma=best_params["gamma"]).fit(...)
    raise NotImplementedError


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    X_train, X_test, y_train, y_test, _ = build_train_test(
        data_dir / "KDDTrain+.txt",
        data_dir / "KDDTest+.txt",
    )

    best = run_pso(X_train, y_train)
    print(f"PSO best params: {best}")

    model = train_optimized_svm(X_train, y_train, best)
    metrics = evaluate(model, X_test, y_test)
    metrics["best_params"] = best
    save_results(metrics, "pso_svm")
