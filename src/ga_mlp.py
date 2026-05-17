"""GA-optimised MLP for NSL-KDD.

A Genetic Algorithm (DEAP) tunes the MLP architecture and key hyperparameters.
Each individual encodes:
    [hidden_layer_1, hidden_layer_2, learning_rate, alpha]
where hidden_layer_2 = 0 means "no second hidden layer".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from preprocessing import build_train_test
from baseline import evaluate, save_results

# Gene bounds — each gene is sampled within its range.
GENE_BOUNDS = {
    "hidden_layer_1": (16, 256),     # int
    "hidden_layer_2": (0, 128),      # int, 0 = single hidden layer
    "learning_rate":  (1e-4, 1e-1),  # float, log-uniform
    "alpha":          (1e-5, 1e-2),  # float, log-uniform (L2 penalty)
}

GA_OPTIONS = {
    "population_size": 20,
    "generations":     15,
    "cxpb":            0.6,   # crossover probability
    "mutpb":           0.3,   # mutation probability
    "tournament_size": 3,
}


def decode(individual: list) -> dict:
    """Convert a raw individual into MLP keyword arguments."""
    # TODO: round int genes, build hidden_layer_sizes tuple, return dict
    raise NotImplementedError


def fitness(individual: list, X_train: np.ndarray, y_train: np.ndarray) -> tuple[float]:
    """3-fold CV F1-macro score (DEAP expects a tuple)."""
    # TODO: decode -> MLPClassifier(**params, max_iter=...) -> cross_val_score
    # Return (mean_f1,) — DEAP maximises by default when weights=(1.0,).
    raise NotImplementedError


def build_toolbox(X_train: np.ndarray, y_train: np.ndarray):
    """Configure DEAP creator/toolbox: individual, population, operators."""
    # TODO:
    #   creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    #   creator.create("Individual", list, fitness=creator.FitnessMax)
    #   toolbox.register("individual", ...) using GENE_BOUNDS
    #   toolbox.register("mate", tools.cxBlend, alpha=0.5)
    #   toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=..., indpb=0.2)
    #   toolbox.register("select", tools.selTournament, tournsize=3)
    #   toolbox.register("evaluate", fitness, X_train=X_train, y_train=y_train)
    raise NotImplementedError


def run_ga(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Run the GA and return the best decoded parameter set."""
    # TODO: algorithms.eaSimple(...) then return decode(hall_of_fame[0])
    raise NotImplementedError


def train_optimized_mlp(X_train: np.ndarray, y_train: np.ndarray, best_params: dict):
    """Fit final MLP on full training set using GA-selected hyperparameters."""
    # TODO: MLPClassifier(**best_params, max_iter=...).fit(X_train, y_train)
    raise NotImplementedError


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    X_train, X_test, y_train, y_test, _ = build_train_test(
        data_dir / "KDDTrain+.txt",
        data_dir / "KDDTest+.txt",
    )

    best = run_ga(X_train, y_train)
    print(f"GA best params: {best}")

    model = train_optimized_mlp(X_train, y_train, best)
    metrics = evaluate(model, X_test, y_test)
    metrics["best_params"] = best
    save_results(metrics, "ga_mlp")
