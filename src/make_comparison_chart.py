"""Generate Figure 5.1: comparative accuracy + macro F1 across the four models.

Numbers read from results/metrics/*.json so the chart always reflects the
current committed results.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def _load(name: str) -> dict:
    with open(METRICS_DIR / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    models_order = [
        ("Baseline SVM", "baseline_svm"),
        ("Baseline MLP", "baseline_mlp"),
        ("PSO-SVM", "pso_svm"),
        ("GA-MLP", "ga_mlp"),
    ]

    labels = [m[0] for m in models_order]
    accuracy = [_load(m[1])["accuracy"] for m in models_order]
    f1_macro = [_load(m[1])["f1_macro"] for m in models_order]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    bars_acc = ax.bar(x - width / 2, accuracy, width,
                      label="Accuracy", color="#3B6FB6", edgecolor="white")
    bars_f1 = ax.bar(x + width / 2, f1_macro, width,
                     label="Macro F1-Score", color="#E07B39", edgecolor="white")

    for bars in (bars_acc, bars_f1):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_ylabel("Score")
    ax.set_title("Accuracy and Macro F1-Score Across Four NIDS Classifiers")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.50, 0.85)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    out_path = FIGURES_DIR / "comparison_chart.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
