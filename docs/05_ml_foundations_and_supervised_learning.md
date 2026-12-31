[← Module 04: Statistical Inference & A/B Testing](04_statistical_thinking_and_experimentation.md) | [README](../README.md) | [Next: Module 06 — Feature Engineering, Ensembles & Evaluation →](06_ensembles_feature_engineering_and_evaluation.md) | [Español](es/05_ml_foundations_and_supervised_learning.md)

# Module 05: Classical Machine Learning Foundations & Core Algorithms

![Editorial illustration: convex loss contours with gradient descent path and bias-variance curves](../assets/illustration_ml_foundations.png)

Now that you understand database contracts, data types, statistical inference, and geometry, this module builds the **formal foundation of Machine Learning** — from statistical learning theory and exact bias–variance algebra to the optimization objectives of core classical algorithms and a master matrix connecting every **data type** (Module 01B) to the right **loss, split, and model family**.

---

## 1. Formal Statistical Learning Framing

In **supervised learning**, we assume observations $(X_i, Y_i) \in \mathcal{X} \times \mathcal{Y}$ are drawn from an unknown joint probability distribution $P(X, Y)$. Given a loss function $\ell : \hat{\mathcal{Y}} \times \mathcal{Y} \to \mathbb{R}_{\ge 0}$, the **population risk** of a predictor $f : \mathcal{X} \to \hat{\mathcal{Y}}$ is:

$$R(f) = \mathbb{E}_{(X, Y) \sim P}\big[\,\ell(f(X), Y)\,\big]$$

### 1.1 The Bayes-Optimal Predictor $f^*$ & Bayes Risk $R^*$

Even with *infinite data*, the best theoretically achievable function $f^*$ minimizes conditional expected loss at every input $x$. **Notice how the choice of loss directly dictates *what statistic* your model estimates:**

| Task / Loss Function | Formula $\ell(\hat{y}, y)$ | Bayes-Optimal Predictor $f^*(x)$ | Consequence |
| :--- | :--- | :--- | :--- |
| **Squared Error (MSE)** | $(\hat{y} - y)^2$ | $\mathbb{E}[Y \mid X = x]$ | Optimal under Gaussian noise; sensitive to extreme outliers |
| **Absolute Error (MAE)** | $|\hat{y} - y|$ | $\operatorname{median}(Y \mid X = x)$ | Robust to heavy tails & outliers |
| **Pinball (Quantile $\tau$)** | $\max(\tau(y-\hat{y}), (\tau-1)(y-\hat{y}))$ | $Q_\tau(Y \mid X = x)$ | Direct prediction intervals & asymmetric inventory costs |
| **0–1 Classification** | $\mathbb{I}[\hat{y} \neq y]$ | $\arg\max_k P(Y = k \mid X = x)$ | Non-convex, discontinuous (we minimize smooth surrogates!) |
| **Binary Cross-Entropy** | $-[y\ln p + (1-y)\ln(1-p)]$ | $P(Y = 1 \mid X = x)$ | **Strictly proper scoring rule** — outputs calibrated probabilities! |
| **Poisson Deviance** | $\hat{y} - y\ln\hat{y}$ | $\mathbb{E}[Y \mid X = x]$ ($\hat{y} > 0$) | Natural loss for non-negative count data |

The irreducible floor $R^* = R(f^*)$ is the **Bayes risk** — determined purely by overlap/noise in $P(Y \mid X)$.

### 1.2 ERM, SRM & Excess Risk Decomposition

Because $P$ is unknown, we minimize **Empirical Risk (ERM)** over a chosen hypothesis class $\mathcal{H}$:

$$\hat{f}_{\text{ERM}} = \arg\min_{f \in \mathcal{H}} \; \frac{1}{n} \sum_{i=1}^n \ell(f(x_i), y_i)$$

Minimizing unpenalized training error over a huge class $\mathcal{H}$ memorizes noise. **Structural Risk Minimization (SRM)** adds an explicit complexity penalty $\Omega(f)$ (regularization):

$$\hat{f}_{\text{SRM}} = \arg\min_{f \in \mathcal{H}} \; \frac{1}{n} \sum_{i=1}^n \ell(f(x_i), y_i) + \lambda \, \Omega(f)$$

The gap between our learned model and the theoretical optimum splits cleanly into two competing forces:

$$\underbrace{R(\hat{f}) - R^*}_{\text{Excess Risk}} = \underbrace{\Big(\inf_{f \in \mathcal{H}} R(f) - R^*\Big)}_{\text{Approximation Error (class }\mathcal{H}\text{ too small?)}} + \underbrace{\Big(R(\hat{f}) - \inf_{f \in \mathcal{H}} R(f)\Big)}_{\text{Estimation Error (sample }n\text{ too small / overfit?)}}$$

---

## 2. Exact Derivation of the Bias–Variance Decomposition

Assume $Y = f(x) + \varepsilon$ where $\mathbb{E}[\varepsilon] = 0$, $\operatorname{Var}(\varepsilon) = \sigma^2$, and $\varepsilon$ is independent of the training set $\mathcal{D}$. Let $\hat{f}_{\mathcal{D}}(x)$ be the model fitted on random sample $\mathcal{D}$, and define its expected prediction $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$.

Add and subtract $f(x)$ and $\bar{f}(x)$ inside the squared error:

$$\begin{aligned}
\mathbb{E}_{\mathcal{D},\varepsilon}\big[(Y - \hat{f}_{\mathcal{D}}(x))^2\big]
&= \mathbb{E}\big[(f(x) + \varepsilon - \hat{f}_{\mathcal{D}}(x))^2\big] \\
&= \mathbb{E}\big[(f(x) - \hat{f}_{\mathcal{D}}(x))^2\big] + \underbrace{\mathbb{E}[\varepsilon^2]}_{\sigma^2} + \underbrace{2\,\mathbb{E}[\varepsilon]\,\mathbb{E}[f(x)-\hat{f}_{\mathcal{D}}(x)]}_{=\,0\text{ since }\mathbb{E}[\varepsilon]=0} \\
&= \mathbb{E}\big[((f(x) - \bar{f}(x)) + (\bar{f}(x) - \hat{f}_{\mathcal{D}}(x)))^2\big] + \sigma^2 \\
&= \underbrace{(f(x) - \bar{f}(x))^2}_{\operatorname{Bias}^2[\hat{f}(x)]} + \underbrace{\mathbb{E}_{\mathcal{D}}\big[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2\big]}_{\operatorname{Var}[\hat{f}_{\mathcal{D}}(x)]} + \underbrace{\sigma^2}_{\text{Irreducible Noise}}
\end{aligned}$$

*(The cross-term $2(f(x)-\bar{f}(x))\mathbb{E}_{\mathcal{D}}[\bar{f}(x)-\hat{f}_{\mathcal{D}}(x)]$ vanishes identically because $\mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)] = \bar{f}(x)$!)*

| Regime | Train Error | Validation Error | Root Cause | Typical Fixes |
| :--- | :--- | :--- | :--- | :--- |
| **High Bias (Underfitting)** | High | High | Hypothesis class too simple | Richer features, higher capacity, lower $\lambda$ |
| **Balanced Fit** | Low | Low (≈ train) | Complexity matches signal & $n$ | Verify stability across CV folds |
| **High Variance (Overfitting)** | Very low | Much higher than train | Model fits noise in $\mathcal{D}$ | More data, regularization, simpler model, bagging |

---

## 3. Data Splitting Discipline & Data Leakage

### 3.1 Match the Split Strategy to the Data-Generating Process

- **Random `StratifiedKFold`:** Valid **only** when rows are independent and identically distributed (i.i.d.) and no future time ordering exists.
- **`TimeSeriesSplit` / Temporal holdout:** Mandatory for forecasting, churn, fraud, or event logs — **always train strictly on the past and evaluate on the future** (paired with Point-in-Time SQL joins from [Module 01B](01b_databases_and_data_types.md)!).
- **`StratifiedGroupKFold`:** Mandatory whenever multiple rows share an entity (`patient_id`, `user_id`, `slide_id`, `store_id` — see [Cellpose Case Study](10_case_study_cellpose_cell_modeling.md)).
- **Spatial Block CV:** Mandatory for geospatial data to prevent memorizing neighboring coordinates via spatial autocorrelation.

> **Three-way discipline:** Fit parameters on **Train**, choose models/hyperparameters on **Validation / CV**, and evaluate the untouched **Test set once** at the end.

### 3.2 Data Leakage: The #1 Silent Killer in ML

**Data leakage** occurs whenever information unavailable at prediction time contaminates training or validation:
1. **Preprocessing leakage:** Fitting `StandardScaler`, `SimpleImputer`, or target encoders on the full dataset *before* splitting.
2. **Feature-selection leakage:** Screening top-$k$ features on the full dataset before CV *(in `lab04`, this invents `~79%` fake accuracy out of pure Gaussian noise!)*.
3. **Target / temporal leakage:** Including post-outcome columns (`refund_date`, `cancellation_reason`) or failing to enforce `tx_day < as_of_day` in SQL feature queries *(proven in `lab08`)*.
4. **Entity/group leakage:** Letting the same patient, slide, or duplicate record span both train and test.

---

## 4. Exact Mathematical Formulations of Core Classical Algorithms

Every algorithm encodes an **inductive bias** — assumptions about the structure of $f^*$.

### 4.1 Regularized Linear Models (Convex)

Given standardized matrix $X \in \mathbb{R}^{n \times d}$ and intercept $b$ (**never penalize $b$!**):

- **OLS:** $\min_{w,b} \frac{1}{2n}\|Xw + b\mathbf{1} - y\|_2^2$
- **Ridge ($L_2$):** $\min_{w,b} \frac{1}{2n}\|Xw + b\mathbf{1} - y\|_2^2 + \frac{\lambda}{2n}\|w\|_2^2$
  - Closed-form (on centered data): $\hat{w}_{\text{ridge}} = (X^\top X + \lambda I)^{-1} X^\top y$. Adding $\lambda I$ raises every eigenvalue of $X^\top X$ by $\lambda$, guaranteeing invertibility and taming multicollinearity!
- **Lasso ($L_1$):** $\min_{w,b} \frac{1}{2n}\|Xw + b\mathbf{1} - y\|_2^2 + \frac{\lambda}{n}\|w\|_1$
  - The sharp diamond corners of the $L_1$ constraint ball intersect loss contours along coordinate axes, driving irrelevant weights **exactly to zero** (sparse feature selection). Non-differentiable at $0$ → solved via coordinate descent / proximal gradient.
- **ElasticNet:** Combines $\lambda_1 \|w\|_1 + \frac{\lambda_2}{2}\|w\|_2^2$ — keeps correlated feature groups together while still inducing sparsity.

### 4.2 Logistic Regression & Softmax (Strictly Convex)

Models **log-odds** linearly: $\ln\frac{p_i}{1 - p_i} = w^\top x_i + b \iff p_i = \sigma(w^\top x_i + b)$.

Negative log-likelihood (BCE) with $L_2$ penalty:

$$L(w, b) = -\frac{1}{n}\sum_{i=1}^n \big[y_i \ln p_i + (1-y_i)\ln(1-p_i)\big] + \frac{\lambda}{2n}\|w\|_2^2$$

Its gradient is $\nabla_w L = \frac{1}{n} X^\top (p - y) + \frac{\lambda}{n} w$ and its Hessian is:

$$H_w = \frac{1}{n} X^\top \operatorname{diag}\!\big(p_i(1-p_i)\big) X + \frac{\lambda}{n} I \succ 0$$

Because $H_w$ is positive definite for $\lambda > 0$, **Logistic Regression has a unique global minimum** — no bad local optima! For $K > 2$ classes, generalize $\sigma$ to **Softmax**: $P(Y=k \mid x) = \frac{e^{w_k^\top x + b_k}}{\sum_{j=1}^K e^{w_j^\top x + b_j}}$.

### 4.3 Decision Trees (CART)

At node $t$ with $n_t$ samples, CART greedily searches all `(feature j, threshold s)` pairs to maximize **weighted impurity reduction**:

$$\Delta I(t; j, s) = I(t) - \frac{n_L}{n_t} I(t_L) - \frac{n_R}{n_t} I(t_R)$$

- **Gini impurity:** $I_{\text{Gini}}(t) = 1 - \sum_{k=1}^K p_{tk}^2$
- **Shannon entropy:** $I_{\text{Ent}}(t) = -\sum_{k=1}^K p_{tk} \log_2 p_{tk}$
- **Regression variance (MSE):** $I_{\text{MSE}}(t) = \frac{1}{n_t}\sum_{i \in t}(y_i - \bar{y}_t)^2$

Because splits depend *only* on rank order ($x_{ij} \le s$), CART is **invariant to strictly monotonic feature transforms** (scaling, `log`, power transforms do not change splits!). Naive training complexity is roughly $O(n d \log n)$ per level, regularized via `max_depth`, `min_samples_leaf`, and cost-complexity pruning (`ccp_alpha`).

### 4.4 Support Vector Machines (Soft-Margin & Kernel Trick)

With labels $y_i \in \{-1, +1\}$, the soft-margin SVM maximizes the geometric margin $\frac{2}{\|w\|_2}$ subject to slack $\xi_i$:

$$\min_{w, b, \xi} \; \frac{1}{2}\|w\|_2^2 + C \sum_{i=1}^n \xi_i \qquad \text{s.t.} \quad y_i(w^\top x_i + b) \ge 1 - \xi_i, \;\; \xi_i \ge 0$$

Equivalently (unconstrained form), SVM minimizes $L_2$-regularized **Hinge Loss**: $\frac{1}{2}\|w\|_2^2 + C\sum_{i=1}^n \max(0, 1 - y_i(w^\top x_i + b))$. Through the dual formulation, inner products $\phi(x_i)^\top \phi(x_j)$ are replaced directly by a positive semi-definite **kernel** $K(x_i, x_j)$ — e.g., RBF:

$$K_{\text{RBF}}(x, x') = \exp\!\big(-\gamma \|x - x'\|_2^2\big)$$

### 4.5 Generative vs. Discriminative Classifiers

- **Discriminative** (Logistic Regression, SVM, Trees, NNs): Directly model $P(Y \mid X)$ or decision boundaries. Lower asymptotic error on large $n$.
- **Generative** (Naive Bayes, LDA/QDA): Model the joint distribution $P(X \mid Y) P(Y)$ and invert via Bayes' theorem. Stronger sample efficiency when $n$ is tiny and distributional assumptions hold — though Naive Bayes' conditional-independence assumption makes its probabilities notoriously **overconfident** (near `0` or `1`).

| Algorithm | Inductive Bias | Strengths | Weaknesses | Needs Scaling? |
| :--- | :--- | :--- | :--- | :--- |
| **OLS / Ridge / Lasso / ElasticNet** | Linear additive hyperplane | Fast, interpretable, convex | Misses interactions/non-linearities unless engineered | **Yes** |
| **Logistic / Softmax** | Linear log-odds boundary | Calibrated probs, strong baseline | Linear boundary only | **Yes** |
| **k-NN** | Local smoothness in metric space | Zero training, arbitrary local shapes | Slow inference, curse of dimensionality | **Yes** |
| **Naive Bayes** | Conditional feature independence | Blazing fast text/high-dim baseline | Overconfident probabilities | No (GaussianNB: optional) |
| **CART Decision Tree** | Axis-aligned rectangular partitions | Handles mixed scales & interactions | High variance alone; poor extrapolation | No |
| **SVM (Linear / RBF)** | Maximum-margin separation in (kernel) space | Great on small/medium high-dim data | $O(n^2\text{–}n^3)$ kernel training; needs calibration | **Yes** |

---

## 5. Master Design Matrix: Data Type → Loss → Split → Starting Model

Connecting [Module 01B](01b_databases_and_data_types.md) directly to modeling choices:

| Target / Data Type | Recommended Loss / Metric | Proper Validation Split | Strong Starting Model |
| :--- | :--- | :--- | :--- |
| **Continuous ratio (Gaussian noise)** | MSE / RMSE, $R^2$ | `KFold` (or Group/Time) | Ridge → `HistGradientBoostingRegressor` |
| **Heavy-tailed / outlier-heavy target** | MAE / Huber, Median AE | `KFold` (or Group/Time) | `HuberRegressor` / GBDT (`loss="absolute_error"`) |
| **Count target ($\mathbb{Z}_{\ge 0}$)** | Poisson / Tweedie deviance | `KFold` (or Group/Time) | `PoissonRegressor` → GBDT (`loss="poisson"`) |
| **Binary imbalanced ($p \ll 0.5$)** | BCE (Log-Loss) + **PR-AUC**, Brier | `StratifiedKFold` / `StratifiedGroupKFold` | Logistic Regression → GBDT + threshold tuning |
| **Ordinal target ($1 \prec \dots \prec K$)** | Ordinal cumulative / QWK / MAE | `StratifiedKFold` | Proportional odds / thresholded regression / GBDT |
| **Compositional features ($\sum x_j = 1$)** | Depends on target | Match independence unit | **CLR transform** + Ridge/Logistic or GBDT |
| **Time series / Panel forecasting** | MAE / WAPE / Pinball (quantiles) | **`TimeSeriesSplit` (walk-forward)** | Seasonal Naive → GBDT w/ lags shifted ≥ 1 step |
| **Multi-row entity / Microscopy slides** | PR-AUC, ROC-AUC, Brier | **`StratifiedGroupKFold`** | Per-group norm + Logistic / GBDT |
| **Geospatial `(lat, lon)`** | Domain metric | **Spatial Block CV** | Projected/Haversine features + GBDT / Kriging |
| **Right-censored Survival `(T, δ)`** | Partial likelihood / C-index | Stratified on event $\delta$ | Kaplan-Meier → Cox PH / Random Survival Forest |
| **Unstructured Text / Images** | Cross-entropy / macro-F1 | Match entity/time | TF-IDF + Logistic / `regionprops` → Pretrained Transformers / CNNs |

### Always Build Baselines First!

1. **Dummy baseline:** Predicts mean / median / majority class (or seasonal naive in time series).
2. **Simple convex baseline:** Ridge / Logistic Regression inside a leak-free `Pipeline`.

If a complex ensemble or deep neural net fails to clearly beat your convex baseline on the **right validation split**, diagnose **data quality, features, or leakage** before reaching for a bigger model.

---

## 6. Runnable Labs

```bash
MPLBACKEND=Agg python src/lab01_math_gradient_descent.py
MPLBACKEND=Agg python src/lab04_bias_variance_and_leakage.py
```

What [`src/lab04_bias_variance_and_leakage.py`](../src/lab04_bias_variance_and_leakage.py) proves with hard assertions:
- **Part A (Bias–Variance U-curve):** Fits polynomial degrees `1..12` on noisy sine data; shows underfitting at degree 1, sweet spot in the middle, severe overfitting at degree 12, and how **Ridge** stabilizes high-degree fits.
- **Part B (Data Leakage Trap):** Generates **pure random noise** (`n = 200, p = 2000`, true predictability = `50%`). Selecting top 20 features *before* CV reports **`~79%` fake accuracy**. Moving feature selection *inside* `scikit-learn`'s `Pipeline` drops it straight back to honest **`~52%` coin flip**!

![Bias-Variance U-Curve & Data Leakage Trap](../outputs/lab04_bias_variance_leakage.png)

---

## 7. Hands-On Exercises

1. **Prove Bayes-Optimal Predictors:** Using calculus, show that $a^* = \arg\min_a \mathbb{E}[(Y - a)^2]$ is $\mathbb{E}[Y]$, while $a^* = \arg\min_a \mathbb{E}[|Y - a|]$ satisfies $P(Y \le a^*) = 0.5$ (the median).
2. **Verify Positive-Definiteness of Logistic Hessian:** For a small random matrix `X`, compute $H = \frac{1}{n} X^\top \operatorname{diag}(p(1-p)) X + \frac{\lambda}{n} I$ in NumPy and assert all eigenvalues returned by `np.linalg.eigvalsh(H)` are strictly positive.
3. **Manual Ridge Check:** Fit OLS vs. Ridge (`alpha = [0.01, 1, 100]`) inside a `Pipeline(StandardScaler(), Ridge())` on collinear synthetic features and inspect how coefficient norms shrink.
4. **Decision Tree Depth Sweep:** Plot train vs. validation F1 score for `DecisionTreeClassifier(max_depth=d)` across `d = 1..20`. Verify why monotonic feature scaling (`x -> exp(x)`) leaves tree validation accuracy unchanged!
5. **Spot the Leakage:** Audit three snippets: (a) normalizing before `train_test_split`, (b) calling `TimeSeriesSplit` after `df.sample(frac=1)`, (c) computing `user_avg_lifetime_spend` across all years when predicting next month's churn.

---

## Mastery Checklist

- [ ] I can state Bayes-optimal predictors for MSE, MAE, BCE, and 0–1 loss, and decompose excess risk into approximation + estimation error.
- [ ] I can derive the Bias–Variance decomposition algebraically and explain why cross-terms vanish.
- [ ] I know the exact optimization objectives and convexity properties of OLS, Ridge, Lasso, ElasticNet, Logistic Regression, CART, and Soft-Margin/Kernel SVM.
- [ ] I can distinguish generative (Naive Bayes) vs. discriminative (Logistic) classifiers and select the right CV splitter for i.i.d., temporal, grouped, and spatial data.
- [ ] I can use the Master Design Matrix to map any data type from Module 01B to its proper loss, validation split, and starting model.

---

[← Module 04: Statistical Inference & A/B Testing](04_statistical_thinking_and_experimentation.md) | [README](../README.md) | [Next: Module 06 — Feature Engineering, Ensembles & Evaluation →](06_ensembles_feature_engineering_and_evaluation.md) | [Español](es/05_ml_foundations_and_supervised_learning.md)
