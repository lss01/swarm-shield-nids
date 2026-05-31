"""GA-optimised MLP for NSL-KDD.

A Genetic Algorithm (DEAP) tunes the MLP architecture and key hyperparameters.
Each individual encodes:
    [hidden_layer_1, hidden_layer_2, learning_rate, alpha]
where hidden_layer_2 = 0 means "no second hidden layer".
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from deap import base, creator, tools, algorithms

from preprocessing import build_train_test
from baseline import evaluate, save_results

# Gene bounds — each gene is sampled within its range.
# Note: For log-uniform variables, we evolve a raw value from 0.0 to 1.0, 
# then decode it mathematically using the log boundaries.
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
    # 1. Decode continuous representation to bounded integers
    hl1 = int(np.round(GENE_BOUNDS["hidden_layer_1"][0] + individual[0] * (GENE_BOUNDS["hidden_layer_1"][1] - GENE_BOUNDS["hidden_layer_1"][0])))
    hl2 = int(np.round(GENE_BOUNDS["hidden_layer_2"][0] + individual[1] * (GENE_BOUNDS["hidden_layer_2"][1] - GENE_BOUNDS["hidden_layer_2"][0])))
    
    # Structure hidden layers tuple
    hidden_layer_sizes = (hl1, hl2) if hl2 >= 16 else (hl1,)
    
    # 2. Log-uniform decoding for sensitive continuous float hyperparameters
    lr_min, lr_max = np.log10(GENE_BOUNDS["learning_rate"][0]), np.log10(GENE_BOUNDS["learning_rate"][1])
    learning_rate_init = float(10 ** (lr_min + individual[2] * (lr_max - lr_min)))
    
    alpha_min, alpha_max = np.log10(GENE_BOUNDS["alpha"][0]), np.log10(GENE_BOUNDS["alpha"][1])
    alpha = float(10 ** (alpha_min + individual[3] * (alpha_max - alpha_min)))
    
    return {
        "hidden_layer_sizes": hidden_layer_sizes,
        "learning_rate_init": learning_rate_init,
        "alpha": alpha,
    }


def fitness(individual: list, X_train: np.ndarray, y_train: np.ndarray) -> tuple[float]:
    """3-fold CV F1-macro score (DEAP expects a tuple)."""
    params = decode(individual)
    
    try:
        # Keep max_iter low during optimization cycles so the GA finishes rapidly!
        model = MLPClassifier(**params, max_iter=15, early_stopping=True, random_state=42)
        
        # Calculate 3-fold cross-validation targeting macro F1
        scores = cross_val_score(model, X_train, y_train, cv=3, scoring="f1_macro", n_jobs=-1)
        mean_f1 = float(np.mean(scores))
        
        return (mean_f1,)
    except Exception:
        # Return failing fitness evaluation if dimensions collapse or explode
        return (0.0,)


def build_toolbox(X_train: np.ndarray, y_train: np.ndarray) -> base.Toolbox:
    """Configure DEAP creator/toolbox: individual, population, operators."""
    # Check if classes are already created to avoid runtime duplicate errors
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMax)
        
    toolbox = base.Toolbox()
    
    # Initialize all 4 genes uniformly in normalized [0.0, 1.0] workspace
    toolbox.register("attr_float", random.uniform, 0.0, 1.0)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=4)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    # Genetic Operators
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=GA_OPTIONS["tournament_size"])
    toolbox.register("evaluate", fitness, X_train=X_train, y_train=y_train)
    
    return toolbox


def run_ga(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Run the GA and return the best decoded parameter set."""
    toolbox = build_toolbox(X_train, y_train)
    
    pop = toolbox.population(n=GA_OPTIONS["population_size"])
    hof = tools.HallOfFame(1)
    
    # Track population performance records across generations
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", np.max)
    stats.register("avg", np.mean)
    
    print(f"[ga_mlp] Starting optimization loop over {GA_OPTIONS['generations']} generations...")
    algorithms.eaSimple(
        pop, toolbox, 
        cxpb=GA_OPTIONS["cxpb"], 
        mutpb=GA_OPTIONS["mutpb"], 
        ngen=GA_OPTIONS["generations"], 
        stats=stats, halloffame=hof, verbose=True
    )
    
    # Repair bounds for individuals exposed to blending mutations
    best_ind = hof[0]
    for i in range(len(best_ind)):
        best_ind[i] = max(0.0, min(1.0, best_ind[i]))
        
    return decode(best_ind)


def train_optimized_mlp(X_train: np.ndarray, y_train: np.ndarray, best_params: dict) -> MLPClassifier:
    """Fit final MLP on full training set using GA-selected hyperparameters."""
    print(f"[ga_mlp] Building final model with max cycles using parameters: {best_params}")
    model = MLPClassifier(**best_params, max_iter=200, early_stopping=True, random_state=42)
    model.fit(X_train, y_train)
    return model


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