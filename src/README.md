# Executable Labs (`src/`)

Every lab in this folder is **self-contained, deterministic, and offline-ready** (synthetic or `scikit-learn` datasets, fixed random seeds). Each script prints quantitative results, runs internal `assert` checks proving the concept it teaches, and saves a high-resolution PNG plot into [`../outputs/`](../outputs/).

## Run All Labs at Once

```bash
# macOS / Linux
MPLBACKEND=Agg python scripts/run_all.py

# Windows (PowerShell)
$env:MPLBACKEND="Agg"; python scripts/run_all.py
```

## Lab Index

| Lab | Script | Module(s) | Output Figure | What It Verifies |
| :--- | :--- | :--- | :--- | :--- |
| **01** | [`lab01_math_gradient_descent.py`](lab01_math_gradient_descent.py) | [02](../docs/02_math_for_data_and_ml.md), [05](../docs/05_ml_foundations_and_supervised_learning.md) | `outputs/lab01_gradient_descent.png` | Finite-difference gradient check `< 1e-6`, GD matches closed-form OLS, monotonic L2 shrinkage |
| **02** | [`lab02_eda_and_data_cleaning.py`](lab02_eda_and_data_cleaning.py) | [03](../docs/03_data_analysis_and_wrangling.md) | `outputs/lab02_eda_cleaning.png` | Deduplication, invalid age cleanup, MNAR missingness signal, live Simpson's Paradox |
| **03** | [`lab03_ab_testing_and_statistics.py`](lab03_ab_testing_and_statistics.py) | [04](../docs/04_statistical_thinking_and_experimentation.md) | `outputs/lab03_ab_testing_peeking.png` | z-test ≈ permutation test, power curves, 1,000-trial A/A peeking inflation (`>15%` FPR vs `~5%`) |
| **04** | [`lab04_bias_variance_and_leakage.py`](lab04_bias_variance_and_leakage.py) | [05](../docs/05_ml_foundations_and_supervised_learning.md) | `outputs/lab04_bias_variance_leakage.png` | Polynomial Bias–Variance U-curve, Ridge rescue, fake `>75%` leaky CV accuracy on pure noise vs honest `~50%` |
| **05** | [`lab05_classification_ensembles_calibration.py`](lab05_classification_ensembles_calibration.py) | [06](../docs/06_ensembles_feature_engineering_and_evaluation.md) | `outputs/lab05_ensembles_calibration.png` | Leak-free `ColumnTransformer` Pipelines at 5% prevalence, PR-AUC vs ROC-AUC, calibration & profit threshold |
| **06** | [`lab06_unsupervised_and_mlp_from_scratch.py`](lab06_unsupervised_and_mlp_from_scratch.py) | [07](../docs/07_unsupervised_learning_and_dimensionality.md), [08](../docs/08_bridge_to_deep_learning_and_modern_ai.md) | `outputs/lab06_unsupervised_and_mlp.png` | PCA scree variance, DBSCAN (`ARI > 0.90`) vs K-Means on moons, pure-NumPy MLP backprop (`>92%` test acc) |
| **07** | [`lab07_cellpose_single_cell_modeling.py`](lab07_cellpose_single_cell_modeling.py) | [Case Study](../docs/10_case_study_cellpose_cell_modeling.md) | `outputs/lab07_cellpose_cell_modeling.png` | Cellpose-style masks → tabular features, border/debris QC, slide-leakage drop (`StratifiedGroupKFold`), and MAD normalization recovery (`ROC-AUC > 0.90`) |
| **08** | [`lab08_databases_data_types_and_pit_joins.py`](lab08_databases_data_types_and_pit_joins.py) | [01B](../docs/01b_databases_and_data_types.md), [05](../docs/05_ml_foundations_and_supervised_learning.md) | `outputs/lab08_databases_pit_joins.png` | SQLite fan-out join inflation vs CTE fix, `NOT IN` NULL trap, Point-in-Time (`ASOF`) SQL vs leaky future join, cyclical midnight `sin/cos`, and compositional simplex trap |
