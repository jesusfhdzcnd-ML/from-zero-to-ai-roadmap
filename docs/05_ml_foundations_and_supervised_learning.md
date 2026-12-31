[← Module 04: Statistical Inference & A/B Testing](04_statistical_thinking_and_experimentation.md) | [README](../README.md) | [Next: Module 06 — Feature Engineering, Ensembles & Evaluation →](06_ensembles_feature_engineering_and_evaluation.md)

# Module 05: Classical Machine Learning Foundations & Core Algorithms

Now that you can wrangle messy data, understand its geometry, and reason statistically under uncertainty, you are finally ready for **Machine Learning** — the science of learning patterns from data that **generalize to unseen examples**.

---

## 1. The Core Problem: Generalization, Not Memorization

In **supervised learning**, we are given labeled pairs $\{(x_i, y_i)\}_{i=1}^n$ drawn from an unknown distribution $\mathcal{D}$, and want a function $f_\theta : \mathcal{X} \to \mathcal{Y}$ that minimizes expected loss on **future, unseen data**:

$$\min_\theta \; \mathbb{E}_{(x,y)\sim \mathcal{D}}\big[\,\ell(f_\theta(x), y)\,\big]$$

- **Regression:** $y \in \mathbb{R}$ (house price, demand forecast, delivery time).
- **Binary Classification:** $y \in \{0, 1\}$ (fraud, churn, spam, click).
- **Multiclass Classification:** $y \in \{1, \dots, K\}$ (ticket category, product class).

A lookup table achieves **0.0 training error** and completely fails on new data. That is the fundamental tension in all of ML and AI.

---

## 2. Bias–Variance Tradeoff (Underfitting vs. Overfitting)

For squared-error regression, expected prediction error at a test point decomposes cleanly into three parts:

$$\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(\text{Bias}[\hat{f}(x)]\big)^2}_{\text{Underfitting}} + \underbrace{\operatorname{Var}[\hat{f}(x)]}_{\text{Overfitting}} + \underbrace{\sigma^2}_{\text{Irreducible noise}}$$

| Regime | Train Error | Validation Error | Root Cause | Typical Fixes |
| :--- | :--- | :--- | :--- | :--- |
| **High Bias (Underfitting)** | High | High | Model too simple for the pattern | Better features, richer model, less regularization |
| **Good Fit (Sweet Spot)** | Low | Low (close to train) | Complexity matches true signal | Verify robustness across CV folds |
| **High Variance (Overfitting)** | Very low | Much higher than train | Model memorizes noise | More data, regularization, simpler model, bagging |

---

## 3. Data Splitting Discipline & Data Leakage

### 3.1 Always Split First — and Match Reality!

- **Random Train / Val / Test split:** Only safe when rows are independent and identically distributed (i.i.d.).
- **Temporal split:** For forecasting, churn, fraud, or user logs — **always train on the past and test on the future!** Random splits cheat by letting the model peek forward in time.
- **Group split:** If one patient has 10 X-rays or one user has 50 transactions, **keep every row from the same group inside the same split** (`GroupKFold`). Otherwise the model memorizes the patient instead of the disease!

> **Three-way split rule:** Use **Train** to fit parameters, **Validation** (or Cross-Validation) to pick models/hyperparameters, and touch the **Test set once** at the very end for your honest final report.

### 3.2 Data Leakage: The #1 Silent Killer in ML

**Data leakage** happens when information from outside the training data (future events, target proxies, or test-set statistics) sneaks into model training. It makes mediocre or broken models look amazing in development — and crash in production.

Three classic forms:
1. **Preprocessing leakage:** Calling `StandardScaler().fit_transform(X)` or `imputer.fit_transform(X)` *before* splitting.
2. **Feature-selection leakage:** Filtering top-$k$ correlated features on the full dataset *before* running cross-validation. *(In `lab04`, this creates fake **>80% accuracy on pure random coin-flip noise!**)*
3. **Target / temporal leakage:** Including a feature like `refund_issued_date` or `account_cancellation_reason` when predicting whether a customer will churn *before* they cancel.

---

## 4. Core Classical Algorithms (Intuition, Math & Tradeoffs)

Every algorithm makes an **inductive bias** — an assumption about what the true function looks like.

| Algorithm | Key Mechanism | Strengths | Weaknesses | Needs Scaling? |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | $\hat{y} = w^\top x + b$, minimizes MSE | Fast, interpretable, convex | Linear only, sensitive to outliers | Helpful (required with regularization) |
| **Ridge ($L_2$)** | MSE + $\lambda \|w\|_2^2$ | Stable under collinearity, shrinks weights smoothly | Keeps all features non-zero | **Yes** |
| **Lasso ($L_1$)** | MSE + $\lambda \|w\|_1$ | Sparse weights (automatic feature selection) | Arbitrary choice among correlated features | **Yes** |
| **ElasticNet** | MSE + $\lambda_1 \|w\|_1 + \lambda_2 \|w\|_2^2$ | Combines sparsity + stability | Two hyperparameters | **Yes** |
| **Logistic Regression** | $\hat{p} = \sigma(w^\top x + b)$, Log-Loss | Calibrated probabilities, fast, awesome baseline | Linear decision boundary | **Yes** |
| **k-NN** | Majority/mean of $k$ closest points | Zero training, captures local shapes | Slow inference, fails in high dimensions | **Yes** |
| **Naive Bayes** | Bayes' theorem w/ conditional independence | Blazing fast, great text/high-dim baseline | Independence assumption often wrong (overconfident probs) | No |
| **Decision Tree** | Greedy axis-aligned splits (Gini/Entropy/MSE) | Interpretable, handles non-linearities & interactions | High variance, overfits easily alone | No |
| **SVM (RBF/Linear)** | Maximum-margin separating hyperplane + kernels | Strong in small/medium high-dim datasets | Slow on large $n$, uncalibrated by default | **Yes** |

### 4.1 Regularization: Taming Variance

- **Ridge ($L_2$):** Penalizes squared magnitude. Never zeroes weights completely; spreads weight across correlated predictors.
- **Lasso ($L_1$):** Penalizes absolute value. Corners of the $L_1$ diamond push irrelevant coefficients **exactly to zero**!
- **Decision Tree regularization:** Limit `max_depth`, raise `min_samples_leaf`, or apply cost-complexity pruning (`ccp_alpha`).

> **Never forget:** In linear models, **never penalize the intercept $b$**, and **always standardize features first** — otherwise a feature measured in meters gets penalized 1,000,000× differently than the same feature in millimeters!

### 4.2 Decision Trees: How Splits Are Chosen

At each node, a classification tree searches for the `(feature, threshold)` split that minimizes weighted impurity:

- **Gini impurity:** $G(p) = 1 - \sum_{k=1}^K p_k^2$
- **Entropy:** $H(p) = -\sum_{k=1}^K p_k \log_2 p_k$

Notice trees only care about the **rank ordering** of feature values — multiplying a column by 1,000 does not change splits at all. That is why tree-based models do **not** require feature scaling!

### 4.3 Baseline First! (The Golden ML Rule)

Before building anything fancy, build **two trivial baselines**:
1. **Dummy baseline:** Always predict the mean (regression) or majority class (classification).
2. **Simple linear baseline:** Ridge / Logistic Regression inside a clean `Pipeline`.

If your sophisticated neural net or ensemble does not comfortably beat Logistic Regression on cross-validation, **you have a data or feature problem — not a model problem**.

---

## 5. Runnable Labs

Run both companion labs:

```bash
MPLBACKEND=Agg python src/lab01_math_gradient_descent.py
MPLBACKEND=Agg python src/lab04_bias_variance_and_leakage.py
```

What [`src/lab04_bias_variance_and_leakage.py`](../src/lab04_bias_variance_and_leakage.py) proves with hard assertions:
- **Part A (Bias–Variance U-curve):** Fits polynomial degrees `1..12` on noisy sine data; shows underfitting at degree 1, sweet spot in the middle, massive overfitting at degree 12, and how **Ridge** rescues high-degree models.
- **Part B (Data Leakage Trap):** Generates **pure random noise** (`n = 200, p = 2000`, true predictability = `50%`). Selecting the top 20 features *before* CV reports **`>75%` fake accuracy**. Moving feature selection *inside* `scikit-learn`'s `Pipeline` immediately drops accuracy back to honest **`~50%` coin flip**!

![Bias-Variance U-Curve & Data Leakage Trap](../outputs/lab04_bias_variance_leakage.png)

---

## 6. Hands-On Exercises

1. **Manual Ridge Check:** Using `sklearn.datasets.fetch_california_housing` (or synthetic collinear features), fit OLS vs. Ridge with `alpha = [0.01, 1, 100]` inside a `Pipeline(StandardScaler(), Ridge())`. Inspect how coefficient norms shrink.
2. **Decision Tree Depth Sweep:** Plot train vs. validation F1 score for `DecisionTreeClassifier(max_depth=d)` across `d = 1..20`. Identify underfitting, sweet spot, and overfitting.
3. **Spot the Leakage:** Audit these three snippets and explain what leaks:
   - (a) Normalizing the entire DataFrame with `(df - df.mean()) / df.std()` before `train_test_split`.
   - (b) Using `TimeSeriesSplit` after calling `df.sample(frac=1)`.
   - (c) Encoding a feature `user_avg_lifetime_spend` across all years when predicting next month's purchase.
4. **Always Compare Against Dummy:** Fit `DummyClassifier(strategy="most_frequent")` on a 95/5 imbalanced dataset and explain why its `95%` accuracy is useless.

---

## Mastery Checklist

- [ ] I can explain the Bias–Variance tradeoff and diagnose underfitting vs. overfitting from train/val curves.
- [ ] I know when to use random, temporal, and group splits.
- [ ] I can identify preprocessing, feature-selection, target, and temporal data leakage on sight.
- [ ] I can compare Linear/Logistic Regression, Ridge/Lasso, k-NN, Naive Bayes, Decision Trees, and SVMs (and know which require scaling).
- [ ] I always establish a dummy baseline and a simple linear baseline before trying complex models.

---

[← Module 04: Statistical Inference & A/B Testing](04_statistical_thinking_and_experimentation.md) | [README](../README.md) | [Next: Module 06 — Feature Engineering, Ensembles & Evaluation →](06_ensembles_feature_engineering_and_evaluation.md)
