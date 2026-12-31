# From Zero to AI: Data Analysis & Machine Learning First

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy & Pandas](https://img.shields.io/badge/NumPy%20%7C%20Pandas%20%7C%20SciPy-Data%20Stack-150458)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Classical%20ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Verify Labs](https://github.com/jesusfhdzcnd-ML/from-zero-to-ai-roadmap/actions/workflows/verify.yml/badge.svg)](https://github.com/jesusfhdzcnd-ML/from-zero-to-ai-roadmap/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **comprehensive, no-hype, from-scratch roadmap** to breaking into Artificial Intelligence the right way — by mastering **Python, SQL, Math, Data Analysis, Statistical Thinking, and Classical Machine Learning** *before* jumping into Deep Learning, Transformers, and LLMs.

> **Why this repo exists:** Whenever someone asks *"How do I get into AI?"*, they are usually handed a list of flashy LLM demos. That skips the foundation. Real AI engineering rests on understanding messy data, uncertainty, generalization, leakage, calibration, and rigorous evaluation. This repository teaches the entire stack cleanly in plain English — backed by **10 core study modules, 2 practical guides & case studies, and 7 verified, runnable Python labs**.

---

## The Learning Pyramid

Every layer unlocks the one above it. Skip the bottom layers and everything on top becomes fragile guesswork.

```mermaid
flowchart TB
    L4["Phase 4 — Weeks 23–32: Deep Learning, Modern AI & Portfolio<br/>(MLPs, Backprop, Transformers, RAG, Evals, MLOps & Capstones)"]
    L3["Phase 3 — Weeks 14–22: Classical Machine Learning<br/>(Bias-Variance, Leakage, Ensembles, Metrics, Calibration, PCA, Clustering)"]
    L2["Phase 2 — Weeks 7–13: Data Analysis & Statistical Thinking<br/>(NumPy, Pandas, EDA, Missingness, A/B Testing, Peeking, Causality)"]
    L1["Phase 1 — Weeks 1–6: Engineering & Math Foundations<br/>(Python, SQL, Git, Linear Algebra, Calculus, Probability & Bayes)"]

    L1 --> L2 --> L3 --> L4
```

---

## Visual Gallery of Verified Labs

Every figure below is generated reproducibly by [`scripts/run_all.py`](scripts/run_all.py) (checked in CI on every push). Each lab contains **internal quantitative `assert` checks** proving the concept it teaches — no fake mockups, no hand-waving.

| Lab 01 — Gradient Descent & Ridge (Modules 02, 05) | Lab 02 — Cleaning Audit & Simpson's Paradox (Module 03) |
| :---: | :---: |
| ![Gradient Descent & Regularization](outputs/lab01_gradient_descent.png) | ![EDA, Cleaning & Simpson's Paradox](outputs/lab02_eda_cleaning.png) |
| *Analytical gradients verified vs. finite differences (`<1e-6`), exact OLS convergence, learning-rate dynamics, and L2 shrinkage.* | *Automated audit, MNAR missingness signal preservation, right-skew warning, and a live trend reversal across subgroups.* |

| Lab 03 — A/B Testing Power & Peeking Trap (Module 04) | Lab 04 — Bias–Variance & Data Leakage (Module 05) |
| :---: | :---: |
| ![A/B Testing Power & Peeking Inflation](outputs/lab03_ab_testing_peeking.png) | ![Bias-Variance U-Curve & Data Leakage Trap](outputs/lab04_bias_variance_leakage.png) |
| *1,000 null A/A trials proving continuous peeking inflates false positives far past `5%`, plus power curves & permutation test.* | *Polynomial U-curve + Ridge rescue, and fake **`>75%` leaky CV accuracy on pure random noise** vs. honest `~50%` Pipeline CV.* |

| Lab 05 — Ensembles, Calibration & Profit (Module 06) | Lab 06 — PCA, DBSCAN & Pure-NumPy MLP (Modules 07, 08) |
| :---: | :---: |
| ![Imbalanced Ensembles, Calibration & Profit Threshold](outputs/lab05_ensembles_calibration.png) | ![PCA, K-Means vs DBSCAN & MLP from Scratch](outputs/lab06_unsupervised_and_mlp.png) |
| *Leak-free `ColumnTransformer` pipelines at 5% prevalence: ROC vs. PR-AUC, reliability diagrams, and cost-optimal thresholds.* | *PCA scree plot, DBSCAN vs. K-Means on two moons, and a **pure-NumPy MLP trained via manual backprop** (`>92%` test accuracy).* |

| Lab 07 — Cellpose Single-Cell Modeling (Applied Case Study) | |
| :---: | :---: |
| ![Cellpose Single-Cell Modeling, QC & Slide-Leakage Audit](outputs/lab07_cellpose_cell_modeling.png) | **From Cellpose Masks to Validated Biology**<br/><br/>*Integer label masks → morphology/intensity/`cKDTree` table, automated border & debris QC, slide-level leakage proof (`StratifiedGroupKFold`), and per-slide MAD normalization restoring cross-slide generalization.*<br/><br/>[Read the Case Study →](docs/10_case_study_cellpose_cell_modeling.md) |

---

## Complete Curriculum (Modules 00–09)

Start at Module 00 and work sequentially. Every module includes intuition, math (when it earns its place), code examples, common pitfalls, exercises, and a Mastery Checklist.

| Module | Guide | Key Skills & Topics | Companion Lab(s) |
| :--- | :--- | :--- | :--- |
| **00. Start Here** | [`docs/00_why_data_and_ml_first.md`](docs/00_why_data_and_ml_first.md) | Why Data & ML come first, 7 beginner traps, environment setup, 24–32 week plan | — |
| **01. Python, SQL & Git** | [`docs/01_python_and_developer_foundations.md`](docs/01_python_and_developer_foundations.md) | Python idioms, type hints, SQL joins/CTEs/window functions, Git hygiene | — |
| **02. Essential Math** | [`docs/02_math_for_data_and_ml.md`](docs/02_math_for_data_and_ml.md) | Linear algebra, SVD, cosine similarity, gradients, Bayes, CLT, MLE vs. MAP | [`lab01`](src/lab01_math_gradient_descent.py) |
| **03. Data Analysis & EDA** | [`docs/03_data_analysis_and_wrangling.md`](docs/03_data_analysis_and_wrangling.md) | NumPy broadcasting, Pandas, 6-point audit, MCAR/MAR/MNAR, outliers, Simpson's paradox | [`lab02`](src/lab02_eda_and_data_cleaning.py) |
| **04. Statistics & A/B Tests** | [`docs/04_statistical_thinking_and_experimentation.md`](docs/04_statistical_thinking_and_experimentation.md) | CIs, bootstrap, p-values, power, peeking inflation, SRM, multiple testing, causal DAGs | [`lab03`](src/lab03_ab_testing_and_statistics.py) |
| **05. ML Foundations** | [`docs/05_ml_foundations_and_supervised_learning.md`](docs/05_ml_foundations_and_supervised_learning.md) | Generalization, bias–variance, splits, **data leakage**, core supervised algorithms | [`lab01`](src/lab01_math_gradient_descent.py), [`lab04`](src/lab04_bias_variance_and_leakage.py) |
| **06. Ensembles & Evaluation** | [`docs/06_ensembles_feature_engineering_and_evaluation.md`](docs/06_ensembles_feature_engineering_and_evaluation.md) | Feature engineering, `Pipeline`, Random Forest, GBDTs, PR-AUC, calibration, thresholding | [`lab05`](src/lab05_classification_ensembles_calibration.py) |
| **07. Unsupervised Learning** | [`docs/07_unsupervised_learning_and_dimensionality.md`](docs/07_unsupervised_learning_and_dimensionality.md) | Curse of dimensionality, PCA, t-SNE/UMAP warnings, K-Means, DBSCAN, Isolation Forest | [`lab06`](src/lab06_unsupervised_and_mlp_from_scratch.py) |
| **08. Bridge to Modern AI** | [`docs/08_bridge_to_deep_learning_and_modern_ai.md`](docs/08_bridge_to_deep_learning_and_modern_ai.md) | Classical ML vs. DL, MLPs & backprop, AdamW, Transformers, embeddings, RAG & LLM evals | [`lab06`](src/lab06_unsupervised_and_mlp_from_scratch.py) |
| **09. MLOps & Career** | [`docs/09_mlops_projects_and_career_roadmap.md`](docs/09_mlops_projects_and_career_roadmap.md) | Production habits, FastAPI/Docker, **6 Capstone blueprints**, GitHub & interview prep | — |
| **Case Study: Cellpose** | [`docs/10_case_study_cellpose_cell_modeling.md`](docs/10_case_study_cellpose_cell_modeling.md) | Single-cell feature extraction from Cellpose masks, QC, batch norm, slide leakage, spatial & temporal modeling | [`lab07`](src/lab07_cellpose_single_cell_modeling.py) |
| **Guide: Cloud VMs & Colab** | [`docs/11_cloud_vms_and_google_colab.md`](docs/11_cloud_vms_and_google_colab.md) | Google Colab Linux VMs, **Google AI Pro** Compute Units, T4/L4/A100 selection, `nvidia-smi`, Drive vs. `/content`, secrets & auto-shutdown | — |

Looking for the best external books, free courses, and datasets? See **[`RESOURCES.md`](RESOURCES.md)**.

---

## Suggested 24–32 Week Roadmap

Assuming **8–12 hours/week** (70% building & coding, 30% reading):

1. **Phase 1 — Foundations (Weeks 1–6):** Complete Modules **00–02**. Write clean Python/SQL queries, understand cosine similarity, gradients, and Bayes' theorem, and inspect [`lab01`](src/lab01_math_gradient_descent.py).
2. **Phase 2 — Data & Statistical Rigor (Weeks 7–13):** Complete Modules **03–04**. Audit a messy public dataset end-to-end, catch Simpson's paradox, and internalize power, peeking, and causal DAGs ([`lab02`](src/lab02_eda_and_data_cleaning.py), [`lab03`](src/lab03_ab_testing_and_statistics.py)).
3. **Phase 3 — Classical Machine Learning (Weeks 14–22):** Complete Modules **05–07**. Master leak-free `Pipeline`s, bias–variance diagnostics, GBDTs, PR-AUC, probability calibration, cost-matrix thresholding, PCA, clustering, and anomaly detection ([`lab04`](src/lab04_bias_variance_and_leakage.py), [`lab05`](src/lab05_classification_ensembles_calibration.py), [`lab06`](src/lab06_unsupervised_and_mlp_from_scratch.py)).
4. **Phase 4 — Bridge to AI & Portfolio (Weeks 23–32):** Complete Modules **08–09**. Build a tiny neural net from scratch, move into PyTorch & Transformers, and ship **2–3 standout Capstone projects** to GitHub.

---

## Quickstart (Run All 7 Verified Labs Locally)

No GPU required — every lab runs offline in seconds on a standard laptop.

```bash
git clone https://github.com/jesusfhdzcnd-ML/from-zero-to-ai-roadmap.git
cd from-zero-to-ai-roadmap

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Run all 7 verified labs and regenerate figures in outputs/
MPLBACKEND=Agg python scripts/run_all.py
# Windows PowerShell: $env:MPLBACKEND="Agg"; python scripts/run_all.py
```

---

## Repository Structure

```text
from-zero-to-ai-roadmap/
├── .github/workflows/verify.yml   # Automated CI executing all 7 labs on Python 3.12
├── docs/                          # 10 core modules (00–09) + Cellpose case study + Cloud VMs & Colab guide
├── src/                           # 7 self-contained Python labs with assertions (see src/README.md)
├── outputs/                       # High-DPI verified figures generated by scripts/run_all.py
├── scripts/run_all.py             # Master runner validating exit codes and output figures
├── RESOURCES.md                   # Curated free books, courses, visualizers & datasets
├── CONTRIBUTING.md                # How to contribute fixes, exercises, labs, or translations
├── requirements.txt
└── LICENSE                        # MIT License
```

---

## Contributing & Sharing

If this guide helped you or someone starting out in AI:
- **Star or share** this repository with friends asking where to begin.
- Found a typo, clearer explanation, or great resource? Contributions are warmly welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

Released under the [MIT License](LICENSE) © 2026 Jesús F. Hernández Conde.
