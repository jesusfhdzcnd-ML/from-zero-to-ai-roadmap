[← Module 05: ML Foundations & Supervised Learning](05_ml_foundations_and_supervised_learning.md) | [README](../README.md) | [Next: Module 07 — Unsupervised Learning & Dimensionality →](07_unsupervised_learning_and_dimensionality.md) | [Español](es/06_ensembles_feature_engineering_and_evaluation.md)

# Module 06: Feature Engineering, Ensembles & Rigorous Evaluation

On real-world tabular datasets (finance, healthcare, retail, logistics, fraud, churn), **great features + leak-free pipelines + gradient boosted trees + the right metric** beat complex deep learning models again and again.

This is the module that turns a beginner into someone who can win real applied ML projects.

---

## 1. Feature Engineering Playbook

> "Applied machine learning is basically feature engineering." — Andrew Ng

| Data Type | Transformation | Why It Helps |
| :--- | :--- | :--- |
| **Skewed numeric** (income, price) | `np.log1p(x)` or Yeo-Johnson | Stabilizes variance, pulls extreme tails in for linear models/NNs |
| **Numeric scale differences** | `StandardScaler` / `RobustScaler` | Essential for Ridge/Lasso, Logistic Regression, k-NN, SVM, NNs |
| **Low-cardinality categorical** | `OneHotEncoder(handle_unknown="ignore")` | Avoids inventing fake numeric ordering (`red=1 < blue=2`) |
| **High-cardinality categorical** | Out-of-fold Target Encoding / Frequency Encoding | Prevents huge sparse matrices (must compute **inside CV** to prevent leakage!) |
| **Datetime** | Hour, day-of-week, is_weekend, cyclical `sin`/`cos`, **time since last event** | Captures seasonality; recency is often the #1 predictor in churn/fraud |
| **Missing values** | Impute + `add_indicator=True` | Preserves informative MNAR missingness (Module 03) |
| **Domain interactions** | Ratios & differences (e.g. `debt / income`, `spend_30d / spend_90d`) | Gives linear models and trees immediate business signal |

### 1.1 Cyclical Time Encoding

Hour `23` and hour `0` are **1 hour apart**, not 23! Encode periodicity with sine and cosine:

$$\text{hour\_sin} = \sin\!\left(\frac{2\pi \cdot \text{hour}}{24}\right), \qquad \text{hour\_cos} = \cos\!\left(\frac{2\pi \cdot \text{hour}}{24}\right)$$

---

## 2. Leak-Free Pipelines with `scikit-learn`

Never transform train and test manually in scattered notebook cells. Put **every** learned preprocessing step inside `ColumnTransformer` + `Pipeline`:

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocess = ColumnTransformer([
    ("num", numeric_pipe, num_cols),
    ("cat", categorical_pipe, cat_cols),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=1000)),
])
```

When you pass `model` into `cross_val_score` or `GridSearchCV`, **every fold independently fits its own imputer, scaler, and encoder on `X_train_fold` only**. Zero preprocessing leakage by construction.

---

## 3. Ensemble Methods: Why Combining Trees Dominates Tabular Data

### 3.1 Bagging & Random Forests (Reduce Variance)

- Train $B$ deep, high-variance trees **in parallel** on bootstrap samples of the data.
- At each split, consider only a random subset of features (`max_features="sqrt"`) to **decorrelate** the trees.
- Average their predictions. Errors cancel out, cutting variance dramatically without increasing bias.

### 3.2 Gradient Boosting / GBDTs (Reduce Bias)

Instead of independent trees, boosting builds **shallow trees sequentially**:

1. Start with a simple constant prediction $F_0(x)$ (e.g., mean target or log-odds).
2. At step $m$, compute the **negative gradient (pseudo-residuals)** of the loss function for each training example.
3. Fit a small tree $h_m(x)$ to predict those residuals (focusing on where the current ensemble struggles!).
4. Update with a small learning rate $\eta$ (shrinkage):
   $$F_m(x) = F_{m-1}(x) + \eta \, h_m(x)$$

Modern implementations you should know:
- **`HistGradientBoostingClassifier` / `Regressor`:** Built right into `scikit-learn`, fast histogram binning, native missing-value support!
- **XGBoost:** Battle-tested workhorse with strong regularization and GPU support.
- **LightGBM:** Leaf-wise tree growth; extremely fast on large datasets.
- **CatBoost:** Strong out-of-the-box handling of categorical features with ordered boosting.

---

## 4. Rigorous Evaluation Metrics

### 4.1 Regression Metrics

| Metric | Formula intuition | When to choose |
| :--- | :--- | :--- |
| **MAE** | Mean of $|y - \hat{y}|$ | Interpretable in target units; robust to outliers |
| **RMSE** | $\sqrt{\text{mean}((y - \hat{y})^2)}$ | Penalizes large errors heavily |
| **MAPE** | Mean of $|y - \hat{y}| / |y|$ | Percentage error — **breaks when $y \approx 0$!** |
| **$R^2$** | $1 - \text{SSE} / \text{SST}$ | Variance explained vs. predicting mean (can be **negative** on bad test fits!) |

### 4.2 Classification Metrics (Especially Under Class Imbalance!)

Given confusion matrix counts `TP`, `FP`, `FN`, `TN`:

- **Precision:** $\frac{TP}{TP + FP}$ — *"When we raise an alarm, how often is it real?"*
- **Recall (Sensitivity):** $\frac{TP}{TP + FN}$ — *"Of all real positives, how many did we catch?"*
- **$F_1$ score:** Harmonic mean of precision and recall: $2 \cdot \frac{P \cdot R}{P + R}$.
- **ROC-AUC:** Probability a random positive ranks above a random negative. **Can look overly optimistic on imbalanced data** because `TN` is huge!
- **PR-AUC (Average Precision):** Area under the Precision–Recall curve. **Always inspect PR-AUC on rare events** (fraud, churn, disease, clicks). Random baseline = positive rate (e.g., `0.05`), NOT `0.50`!
- **Log-Loss & Brier Score:** Proper scoring rules that measure **probability quality**, not just hard labels.

### 4.3 Probability Calibration & Decision Thresholds

**Predicting a score is NOT the same as making a decision.**

1. **Calibration:** When a model says *"70% probability of default"*, roughly 70 out of 100 such loans should actually default. Check with a **reliability diagram** (`calibration_curve`) and fix miscalibrated scores via `CalibratedClassifierCV` (Platt scaling or isotonic regression) on validation data.
2. **Never blindly use threshold `0.5`!** If missing a fraud (`FN`) costs `$500` and flagging a good user (`FP`) costs `$10`, the profit-optimal threshold is far below `0.5`:
   $$t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{10}{10 + 500} \approx \mathbf{0.02}$$

---

## 5. Cross-Validation, Tuning & Error Analysis

- **StratifiedKFold:** Default for classification (preserves class balance in every fold).
- **GroupKFold:** When entities repeat across rows.
- **TimeSeriesSplit:** Expanding/rolling walk-forward windows for temporal data.
- **Hyperparameter tuning:** Prefer `RandomizedSearchCV` or Bayesian optimization (**Optuna**) over huge brute-force `GridSearchCV`. Always use **nested CV** (or hold out a clean final test set) so tuning doesn't overfit your CV score.
- **Structured Error Analysis (huge leverage!):** Inspect the **20 worst false positives and 20 worst false negatives** manually. You will routinely discover missing features, mislabeled examples, or segment failures worth far more than tuning `max_depth` from 5 to 6!

---

## 6. Runnable Lab

```bash
MPLBACKEND=Agg python src/lab05_classification_ensembles_calibration.py
```

What [`src/lab05_classification_ensembles_calibration.py`](../src/lab05_classification_ensembles_calibration.py) demonstrates and verifies:
- Builds a realistic **5% positive-rate imbalanced tabular dataset** with mixed numeric/categorical columns and missing values.
- Evaluates `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` using leak-free `ColumnTransformer` + `Pipeline` + `StratifiedKFold`.
- Contrasts **ROC-AUC** vs. **PR-AUC**, plots **reliability/calibration curves** with Brier scores, and optimizes the **business decision threshold** under asymmetric costs (`FN` = `$500`, `FP` = `$25`).

![Imbalanced Ensembles, Calibration & Profit Threshold](../outputs/lab05_ensembles_calibration.png)

---

## 7. Hands-On Exercises

1. **Cost Matrix Thresholding:** In `lab05`, change `COST_FN` from `500` to `100` and observe how the optimal threshold shifts. Compare expected profit at `threshold=0.50` vs. `threshold=optimal`.
2. **Add Missingness Indicators:** Remove `add_indicator=True` from `SimpleImputer` when missingness is informative (MNAR). Measure how much PR-AUC drops!
3. **Manual Error Analysis:** Print the 10 highest-confidence mistakes made by `HistGradientBoostingClassifier` and hypothesize what feature would separate them.
4. **Interpretability Check:** Compute **Permutation Importance** (`sklearn.inspection.permutation_importance`) on the *validation* set and compare it with tree Gini importance (which biases toward high-cardinality numeric features!).

---

## Mastery Checklist

- [ ] I wrap every learned preprocessing step inside `ColumnTransformer` + `Pipeline` to prevent leakage.
- [ ] I can explain the difference between Bagging (Random Forest) and Boosting (GBDT) in terms of bias and variance.
- [ ] I understand why PR-AUC beats ROC-AUC on heavily imbalanced classification problems.
- [ ] I can check probability calibration (reliability curve + Brier score) and optimize decision thresholds using a cost matrix.
- [ ] I perform structured error analysis on worst failures instead of blindly tuning hyperparameters.

---

[← Module 05: ML Foundations & Supervised Learning](05_ml_foundations_and_supervised_learning.md) | [README](../README.md) | [Next: Module 07 — Unsupervised Learning & Dimensionality →](07_unsupervised_learning_and_dimensionality.md) | [Español](es/06_ensembles_feature_engineering_and_evaluation.md)
