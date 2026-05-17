# Swarm Shield — Network Intrusion Detection System

**Network Intrusion Detection Using PSO-Optimized SVM and GA-Optimized MLP: A Comparative Computational Intelligence Approach**

A comparative study of two hybrid computational intelligence models for detecting network intrusions on the NSL-KDD benchmark dataset.

---

## Course Information

- **Course:** SECJ3563 Computational Intelligence
- **Group Name:** Swarm Shield
- **Submission:** Final report due 19 June 2026 · Presentation 26 June 2026

## Team Members

| Name | Matric Number | Role |
|------|---------------|------|
| _[Ling Siew Siew]_ | _[Matric No. A23MJ5060]_ | Group Leader |
| _[Ma Yiman]_ | _[Matric No. A23MJ4005]_ | Sub-Leader |
| _[Christine Shane Ong]_ | _[Matric No. A23MJ5026]_ | Member |

---

## Project Overview

Traditional signature-based intrusion detection struggles against evolving
attacks. This project investigates whether metaheuristic optimisation improves
machine learning classifiers for this task. We compare four models:

1. **Baseline SVM** — Support Vector Machine with default parameters
2. **Baseline MLP** — Multilayer Perceptron with default parameters
3. **PSO-SVM** — SVM with hyperparameters (C, gamma) tuned by Particle Swarm Optimization
4. **GA-MLP** — MLP with architecture/hyperparameters tuned by a Genetic Algorithm

Models are evaluated using accuracy, precision, recall, F1-score, ROC-AUC,
and confusion matrix analysis.

## Dataset

- **NSL-KDD** — benchmark dataset for network intrusion detection.
- The current UNB/CIC page no longer hosts the dataset. The original UNB
  hosting at `nsl.cs.unb.ca/NSL-KDD/` is preserved by the Internet Archive:
  https://web.archive.org/web/20150205070216/http://nsl.cs.unb.ca/NSL-KDD/
  (GitHub mirror: https://github.com/jmnwong/NSL-KDD-Dataset).
- Place the downloaded files in the `data/` directory before running.
  See `data/README.md` for full download instructions.

---

## Repository Structure

```
swarm-shield-nids/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                  # NSL-KDD files (see data/README.md)
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_baseline_models.ipynb
│   ├── 03_pso_svm.ipynb
│   └── 04_ga_mlp.ipynb
├── src/
│   ├── preprocessing.py   # encoding, normalisation, train/test split
│   ├── baseline.py        # plain SVM and MLP
│   ├── pso_svm.py         # PSO-optimised SVM
│   └── ga_mlp.py          # GA-optimised MLP
└── results/
    ├── figures/           # charts, confusion matrices
    └── metrics/           # exported metric tables
```

---

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/lss01/swarm-shield-nids.git
   cd swarm-shield-nids
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download the NSL-KDD dataset and place it in `data/` (see `data/README.md`).

## How to Run

Run the notebooks in order, or execute the scripts:

```bash
python src/preprocessing.py
python src/baseline.py
python src/pso_svm.py
python src/ga_mlp.py
```

Results (figures and metric tables) are written to the `results/` directory.

---

## Workflow (for team members)

- Work on your own branch: `feature/preprocessing`, `feature/pso-svm`,
  `feature/ga-mlp`.
- Open a pull request to merge into `main` once a component works.
- Do not commit large data files or the `venv/` folder (handled by `.gitignore`).

## Tools & Libraries

Python · scikit-learn · pandas · NumPy · Matplotlib · seaborn ·
PySwarms (PSO) · DEAP (GA) · imbalanced-learn (class imbalance)

---

*This repository is submitted as coursework project for SECJ3563 Computational
Intelligence and is intended for academic purposes.*
