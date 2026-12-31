[← Module 01B: Databases & Data Types](01b_databases_and_data_types.md) | [README](../README.md) | [Next: Module 03 — Data Analysis & EDA →](03_data_analysis_and_wrangling.md) | [Español](es/02_math_for_data_and_ml.md)

# Module 02: Essential Mathematics for Data & Machine Learning

You do **not** need a PhD in pure mathematics to excel in Data Analysis, ML, or AI. However, you **do** need genuine working fluency in three pillars:

1. **Linear Algebra** — the language of data, features, embeddings, and neural network layers.
2. **Multivariable Calculus & Optimization** — how models actually *learn* from error.
3. **Probability & Statistics** — how we quantify uncertainty, noise, and generalization.

Every formula below maps directly to real algorithms you will run and inspect in [`src/lab01_math_gradient_descent.py`](../src/lab01_math_gradient_descent.py).

---

## 1. Linear Algebra: The Geometry of Data

### 1.1 Vectors as Data Points & Embeddings

A single row of $d$ numerical features (age, income, clicks, tenure) is a vector $x \in \mathbb{R}^d$. A text embedding from a modern LLM is also just a vector (often $d = 768$ or $1536$).

Key operations:

- **Euclidean ($L_2$) norm (length):**
  $$\|x\|_2 = \sqrt{\sum_{i=1}^d x_i^2}$$
- **Manhattan ($L_1$) norm:**
  $$\|x\|_1 = \sum_{i=1}^d |x_i|$$
- **Dot product:**
  $$x^\top y = \sum_{i=1}^d x_i y_i = \|x\|_2 \|y\|_2 \cos\theta$$
- **Cosine similarity** (how vector search and RAG compare meaning regardless of length!):
  $$\text{cos\_sim}(x, y) = \frac{x^\top y}{\|x\|_2 \|y\|_2} \in [-1, 1]$$

> **Why this matters:** When someone builds a semantic search engine or RAG system over documents with a modern LLM, the retrieval step is literally computing cosine similarity between vectors.

### 1.2 Matrices as Datasets & Linear Transformations

A dataset of $n$ examples and $d$ features is a design matrix $X \in \mathbb{R}^{n \times d}$. A matrix multiplication $Xw$ computes $n$ linear predictions simultaneously:

$$\hat{y} = Xw + b$$

Geometrically, multiplying a vector $v$ by a matrix $A \in \mathbb{R}^{m \times d}$ **rotates, stretches, shears, or projects** space.

- **Rank:** The number of linearly independent columns (the true dimensionality of information in $X$). If one column is `price_usd` and another is `price_eur = 0.92 * price_usd`, they add **zero** new rank — causing **multicollinearity**.
- **Orthogonal matrix ($Q^\top Q = I$):** Pure rotation/reflection; preserves lengths and angles.
- **Inverse ($A^{-1}$):** Undoes $A$ (exists only for square, full-rank matrices). In numerical ML, avoid computing `np.linalg.inv(A)` directly — use `np.linalg.solve(A, b)` for stability and speed.

### 1.3 Eigenvalues, Eigenvectors & SVD (The Heart of PCA)

An eigenvector $v \neq 0$ of a square matrix $A$ is a direction that $A$ only *stretches*, never rotates:

$$Av = \lambda v$$

For *any* rectangular data matrix $X \in \mathbb{R}^{n \times d}$ (even non-square!), the **Singular Value Decomposition (SVD)** factorizes it cleanly:

$$X = U \Sigma V^\top$$

- Columns of $V \in \mathbb{R}^{d \times d}$ are orthonormal **principal directions** in feature space.
- Diagonal entries $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ in $\Sigma$ measure how much spread (energy) lies along each direction.
- If $X$ is column-centered, the sample covariance matrix is $C = \frac{1}{n-1} X^\top X = V \left(\frac{\Sigma^2}{n-1}\right) V^\top$. So **PCA is literally SVD of centered data**!

---

## 2. Multivariable Calculus & Optimization

Training a machine learning model means solving an optimization problem:

$$w^* = \arg\min_w \; L(w)$$

where $L(w)$ is the **loss function** measuring how badly parameters $w$ fit the training data.

### 2.1 Derivatives, Gradients & the Chain Rule

- The **partial derivative** $\frac{\partial L}{\partial w_j}$ asks: *"If I nudge weight $w_j$ up by a tiny amount, how fast does the loss change?"*
- The **gradient** collects all partial derivatives into a vector:
  $$\nabla L(w) = \begin{bmatrix} \frac{\partial L}{\partial w_1} \\ \vdots \\ \frac{\partial L}{\partial w_d} \end{bmatrix}$$
- **Geometric meaning:** $\nabla L(w)$ points in the direction of **steepest ascent**. Therefore $-\nabla L(w)$ points in the direction of **steepest descent**.
- **Chain rule:** If $L = f(g(h(w)))$, then:
  $$\frac{dL}{dw} = \frac{df}{dg} \cdot \frac{dg}{dh} \cdot \frac{dh}{dw}$$
  **Backpropagation in deep learning** is nothing more than applying the multivariable chain rule systematically from the loss back to every weight.

### 2.2 Gradient Descent

Starting from initial parameters $w^{(0)}$, update repeatedly with step size (**learning rate**) $\eta > 0$:

$$w^{(t+1)} = w^{(t)} - \eta \, \nabla L(w^{(t)})$$

| Learning rate $\eta$ | Behavior |
| :--- | :--- |
| Too small | Painfully slow convergence; wastes compute |
| Just right | Smooth, rapid descent into a minimum |
| Too large | Overshoots the valley walls, oscillates wildly, or diverges to `NaN` |

### 2.3 Worked Derivation: Linear Regression & Normal Equations

Mean Squared Error (MSE) loss (with $\frac{1}{2}$ factor for clean derivatives):

$$L(w) = \frac{1}{2n} \|Xw - y\|_2^2$$

Taking the gradient with respect to $w$:

$$\nabla_w L(w) = \frac{1}{n} X^\top (Xw - y)$$

Setting $\nabla_w L(w) = 0$ yields the **Normal Equations** (closed-form global minimum, because MSE is convex!):

$$(X^\top X) w^* = X^\top y$$

And for **Ridge ($L_2$) Regularization**, adding $\frac{\lambda}{2n}\|w\|_2^2$ shrinks large weights and makes $X^\top X + \lambda I$ always invertible even when features are collinear!

### 2.4 Sanity-Checking Gradients Numerically

Whenever you derive a gradient by hand, **verify it against central finite differences**:

$$\frac{\partial L}{\partial w_j} \approx \frac{L(w + \epsilon e_j) - L(w - \epsilon e_j)}{2\epsilon}, \quad \epsilon = 10^{-6}$$

```python
import numpy as np


def numerical_gradient(f, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(w, dtype=float)
    for j in range(len(w)):
        e = np.zeros_like(w, dtype=float)
        e[j] = eps
        grad[j] = (f(w + e) - f(w - e)) / (2.0 * eps)
    return grad
```

> This exact check runs inside [`src/lab01_math_gradient_descent.py`](../src/lab01_math_gradient_descent.py) and asserts `max_diff < 1e-6`. It catches 99% of calculus bugs instantly.

### 2.5 Convex vs. Non-Convex Landscapes

- **Linear & Logistic Regression, Ridge, Lasso, SVM:** **Convex** — every local minimum is the unique global minimum.
- **Neural Networks:** **Non-convex** — rich with saddle points and multiple local minima. That is why initialization, normalization, and optimizers like AdamW matter in Module 08.

---

## 3. Probability & Statistics: Quantifying Uncertainty

Real-world data is noisy, partial, and random. Probability describes the forward process (*given a model, what data might we see?*); statistics does the inverse (*given observed data, what can we infer about the model?*).

### 3.1 Conditional Probability & Bayes' Theorem

$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

- $P(A)$: **Prior** belief before seeing evidence (the *base rate*!).
- $P(B \mid A)$: **Likelihood** of seeing evidence $B$ if $A$ is true.
- $P(A \mid B)$: **Posterior** updated belief after seeing $B$.

**Base-Rate Neglect Example:** Suppose a rare disease affects `1%` of people ($P(D)=0.01$). A test is `95%` sensitive ($P(+ \mid D)=0.95$) and `95%` specific ($P(- \mid \neg D)=0.95$, so $P(+ \mid \neg D)=0.05$). If you test positive, what is the probability you actually have the disease?

$$P(D \mid +) = \frac{0.95 \times 0.01}{0.95 \times 0.01 + 0.05 \times 0.99} = \frac{0.0095}{0.059} \approx \mathbf{16.1\%}$$

Most beginners guess `95%`! This exact intuition also explains why **precision collapses on imbalanced ML classification problems** (Module 06).

### 3.2 Essential Distributions Cheat Sheet

| Distribution | Type | Parameters | Classic Data / ML Appearance |
| :--- | :--- | :--- | :--- |
| **Bernoulli** | Discrete $\{0,1\}$ | $p$ | Single coin flip, click/no-click, binary label |
| **Binomial** | Discrete $\{0..n\}$ | $n, p$ | Number of conversions in $n$ visitors (A/B tests) |
| **Poisson** | Discrete $\{0,1,\dots\}$ | $\lambda$ | Count of events per hour (orders, server errors) |
| **Normal (Gaussian)** | Continuous $\mathbb{R}$ | $\mu, \sigma^2$ | Errors/residuals, sample means (via CLT) |
| **Exponential** | Continuous $[0,\infty)$ | $\lambda$ | Waiting time between random events |

### 3.3 Expectation, Variance, Covariance & Correlation

- **Expectation:** $\mathbb{E}[X] = \sum_x x P(x)$ (or $\int x p(x)\,dx$). Linear: $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$.
- **Variance:** $\operatorname{Var}(X) = \mathbb{E}[(X - \mu)^2]$. Note $\operatorname{Var}(aX) = a^2\operatorname{Var}(X)$.
- **Covariance:** $\operatorname{Cov}(X, Y) = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)]$.
- **Pearson Correlation:**
  $$\rho(X, Y) = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$
  Measures **only linear** relationships! Two variables can have $Y = X^2$ (perfect deterministic dependence) and $\rho = 0$.

### 3.4 Law of Large Numbers (LLN) & Central Limit Theorem (CLT)

- **LLN:** As sample size $n \to \infty$, the sample mean $\bar{X}_n$ converges to the true population mean $\mu$.
- **CLT:** Regardless of the underlying distribution (as long as variance is finite), the distribution of sample means $\bar{X}_n$ approaches a **Normal distribution** centered at $\mu$ with standard error:
  $$\text{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$$
  > **Key insight:** Cutting estimation error in half requires **4× more data**, not 2×!

### 3.5 Maximum Likelihood Estimation (MLE) vs. MAP

- **MLE:** Pick parameters $\theta$ that maximize the probability of the observed data:
  $$\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_{i=1}^n \log P(y_i \mid x_i; \theta)$$
  - Assuming Gaussian noise → maximizing log-likelihood **is literally minimizing MSE**!
  - Assuming Bernoulli labels → maximizing log-likelihood **is literally minimizing Binary Cross-Entropy (Log-Loss)**!
- **MAP (Maximum A Posteriori):** Add a prior $\log P(\theta)$:
  - Gaussian prior on weights $\rightarrow$ **$L_2$ (Ridge) regularization**!
  - Laplace prior on weights $\rightarrow$ **$L_1$ (Lasso) regularization**!

Suddenly, ML loss functions and regularizers stop looking like arbitrary hacks — they are direct consequences of probability!

---

## 4. Runnable Lab

Run the companion lab to watch these concepts come alive:

```bash
MPLBACKEND=Agg python src/lab01_math_gradient_descent.py
```

What [`src/lab01_math_gradient_descent.py`](../src/lab01_math_gradient_descent.py) demonstrates and verifies:
- Pure NumPy linear and logistic regression trained via gradient descent.
- Automatic gradient check against central finite differences (`assert max_diff < 1e-6`).
- Exact match between gradient descent OLS and closed-form Normal Equations.
- Contour visualization of too-small, optimal, and oscillating learning rates, plus $L_2$ shrinkage.

![Gradient Descent & Regularization](../outputs/lab01_gradient_descent.png)

---

## 5. Hands-On Exercises

1. **Cosine Similarity Search:** Create a matrix of 5 normalized random vectors in $\mathbb{R}^4$ and a query vector; find the closest vector using only matrix-vector multiplication in NumPy.
2. **Feature Scaling Geometry:** In `lab01`, multiply one feature by `100` without standardizing it. What happens to the loss contour and gradient descent convergence? Now standardize it and compare.
3. **Derive Logistic Gradient:** Show that the gradient of Binary Cross-Entropy $L(w) = -\frac{1}{n}\sum [y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)]$ with $\hat{p}_i = \sigma(x_i^\top w)$ simplifies to $\frac{1}{n} X^\top (\hat{p} - y)$.
4. **Verify CLT Empirically:** Draw 10,000 samples of size $n=5, 30, 100$ from an Exponential distribution and plot histograms of the sample means.
5. **Bayes Simulation:** Write a 15-line NumPy simulation confirming the `16.1%` positive predictive value from Section 3.1 on 1,000,000 simulated people.

---

## Mastery Checklist

- [ ] I can compute norms, dot products, and cosine similarity and explain how they power embeddings/search.
- [ ] I understand what rank, multicollinearity, and SVD/PCA mean geometrically.
- [ ] I can explain gradient descent, learning-rate behavior, and verify any analytical gradient numerically.
- [ ] I can apply Bayes' theorem correctly without falling for base-rate neglect.
- [ ] I understand why MSE comes from Gaussian MLE, Log-Loss from Bernoulli MLE, and Ridge/Lasso from MAP priors.
- [ ] I know why the CLT gives standard error $\sigma / \sqrt{n}$.

---

[← Module 01B: Databases & Data Types](01b_databases_and_data_types.md) | [README](../README.md) | [Next: Module 03 — Data Analysis & EDA →](03_data_analysis_and_wrangling.md) | [Español](es/02_math_for_data_and_ml.md)
