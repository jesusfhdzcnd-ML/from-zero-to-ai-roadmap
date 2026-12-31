[← Module 03: Data Analysis & EDA](03_data_analysis_and_wrangling.md) | [README](../README.md) | [Next: Module 05 — ML Foundations & Supervised Learning →](05_ml_foundations_and_supervised_learning.md) | [Español](es/04_statistical_thinking_and_experimentation.md)

# Module 04: Statistical Inference, A/B Testing & Causal Thinking

EDA tells you **what happened in your sample**. Statistics tells you **whether that pattern is real or just random noise** — and causal thinking tells you **whether changing X will actually change Y**.

This module is also the secret weapon for modern AI: when you evaluate two prompts, two RAG pipelines, or two ML models, you are running a statistical experiment.

---

## 1. Point Estimates, Confidence Intervals & Bootstrap

A single number (like "conversion rate = `5.2%`") is incomplete without uncertainty. Always quantify **how precise** the estimate is.

### 1.1 Confidence Intervals (CIs)

A 95% confidence interval constructed from a random sample satisfies a **procedural guarantee**: if you repeated the exact sampling experiment 100 times, roughly 95 of those intervals would contain the true population parameter $\theta$.

For a large-sample proportion $\hat{p}$:

$$\text{CI}_{95\%} = \hat{p} \pm 1.96 \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$

### 1.2 The Bootstrap (When Formulas Feel Hard)

The bootstrap estimates uncertainty for *any* metric (median, 95th percentile latency, F1 score, model lift!) without assuming normality:

1. Resample your dataset **with replacement** $B$ times (typically $B = 2000$ to $10000$), keeping the same size $n$.
2. Compute your metric $\hat{\theta}^*_b$ on each resample.
3. Take the 2.5th and 97.5th percentiles of $\{\hat{\theta}^*_b\}$ as your 95% CI.

```python
import numpy as np


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = sb.mean() - sa.mean()
    return np.percentile(diffs, [2.5, 97.5]), diffs.mean()
```

---

## 2. Hypothesis Testing Properly Understood

### 2.1 The Logic

- **Null hypothesis ($H_0$):** "Nothing changed / true effect is zero."
- **Alternative hypothesis ($H_1$):** "There is a real difference ($\neq 0$)."
- **Test statistic:** Measures how far your observed data is from $H_0$ in units of noise.
- **p-value:** The probability of observing a test statistic *at least as extreme* as yours, **assuming $H_0$ is true**.

> **STOP and remember what a p-value is NOT:**
> - It is **NOT** the probability that $H_0$ is true.
> - It is **NOT** the probability your result happened "by chance" in isolation.
> - It is **NOT** a measure of how big or important the effect is!

### 2.2 Type I & Type II Errors

| Reality \ Decision | Fail to reject $H_0$ | Reject $H_0$ |
| :--- | :--- | :--- |
| **$H_0$ is true (no effect)** | Correct | **Type I Error** (False Positive, rate $\alpha$, often `0.05`) |
| **$H_0$ is false (real effect)** | **Type II Error** (False Negative, rate $\beta$) | **Statistical Power** ($1 - \beta$, often `0.80`) |

### 2.3 Statistical Significance vs. Practical Significance

With `n = 10,000,000` users, a conversion rate lift from `5.00%` to `5.01%` can easily yield $p < 0.001$ — **statistically significant**, yet economically worthless if engineering maintenance costs more than the lift!

Always report **three numbers together**:
1. Point estimate of the **effect size** (absolute & relative lift).
2. **95% Confidence Interval** (shows the plausible range of real effects).
3. **p-value** (evidence against $H_0$).

---

## 3. Choosing the Right Test

| Scenario | Recommended Default Test | Notes |
| :--- | :--- | :--- |
| Compare two group means (continuous) | **Welch's t-test** (`equal_var=False`) | Prefer over Student's t-test; safer when variances differ |
| Skewed continuous metric / outliers | **Mann-Whitney U** or **Permutation Test** | Does not assume Gaussian data |
| Compare two conversion proportions | **Two-proportion z-test** / **Fisher's exact** | Use Fisher's exact for small counts |
| Independence of two categorical variables | **Chi-square ($\chi^2$) test** | Check expected cell counts ≥ 5 |
| Comparing 3+ group means | **ANOVA** (or Kruskal-Wallis) + post-hoc correction | Avoid running many uncorrected pairwise t-tests! |
| **Any custom ML / LLM metric** | **Permutation Test** + **Bootstrap CI** | Zero fragile distribution assumptions |

---

## 4. A/B Testing in the Real World (Where Teams Get Burned)

### 4.1 Power Analysis & Sample Size (Before Launching!)

For a two-proportion test comparing baseline rate $p_1$ to target rate $p_2 = p_1 + \text{MDE}$ (Minimum Detectable Effect) with $\alpha = 0.05$ and power $1-\beta = 0.80$, approximate visitors **per variant**:

$$n \approx \frac{2 \bar{p}(1-\bar{p})(z_{1-\alpha/2} + z_{1-\beta})^2}{(p_2 - p_1)^2}$$

Notice the **$1 / \text{MDE}^2$** scaling: detecting a **half-as-big lift** requires **4× as many users**!

### 4.2 The Peeking Problem (Optional Stopping)

If you check your p-value every day as users arrive and stop the experiment the moment $p < 0.05$, your true false-positive rate explodes from `5%` to **`20%–35%+`** — even when variant B is identical to variant A!

**Why?** Random walks fluctuate above and below zero. Checking repeatedly gives noise dozens of chances to cross the threshold.

> You will prove this experimentally in a 1,000-trial Monte Carlo simulation inside [`src/lab03_ab_testing_and_statistics.py`](../src/lab03_ab_testing_and_statistics.py).

**How pros avoid peeking:**
- Fix sample size $n$ in advance and evaluate **once**, OR
- Use **sequential testing / always-valid p-values** designed specifically for continuous monitoring.

### 4.3 Multiple Testing Correction

Test 20 completely useless button colors at $\alpha = 0.05$, and on average **1 will look "statistically significant" purely by luck**!

- **Bonferroni correction** (strict; controls Family-Wise Error Rate): use $\alpha_{\text{adj}} = \alpha / m$ for $m$ tests.
- **Benjamini-Hochberg (FDR)** (balanced; controls False Discovery Rate — great for feature screening and experimentation platforms).

### 4.4 Sample Ratio Mismatch (SRM)

Before interpreting any A/B test, run a **Chi-square check on traffic counts**. If you configured a 50/50 split and got `51,200` in Control vs. `48,800` in Treatment ($p < 10^{-10}$), **stop immediately — your experiment is broken** (bot filtering, redirect bug, or logging loss).

---

## 5. Causal Thinking Basics

> **Correlation is not causation — and prediction is not intervention.**

A machine learning model can predict that *"customers carrying umbrellas have a 90% chance of buying ponchos"*. That does **not** mean handing out umbrellas causes rain or creates demand.

### 5.1 Three Classic Causal Structures (DAGs)

```mermaid
flowchart LR
    subgraph Confounder
      Z1["Z (Plan Tier)"] --> X1["X (Feature Use)"]
      Z1 --> Y1["Y (Retention)"]
    end
    subgraph Mediator
      X2["X (Onboarding)"] --> M2["M (Activation)"] --> Y2["Y (Retention)"]
    end
    subgraph Collider
      X3["X (Coding Skill)"] --> C3["C (Hired)"]
      Y3["Y (Communication)"] --> C3
    end
```

1. **Confounder ($X \leftarrow Z \rightarrow Y$):** **Control for $Z$** (otherwise you get spurious correlation or Simpson's paradox).
2. **Mediator ($X \rightarrow M \rightarrow Y$):** **Do NOT control for $M$** if you want the *total* causal effect of $X$ on $Y$ (you would block part of the real effect).
3. **Collider ($X \rightarrow C \leftarrow Y$):** **Do NOT control for $C$!** Conditioning on a collider *creates* fake correlation between independent causes (e.g., among hired people, lower coding skill can correlate with higher communication skill).

### 5.2 Hierarchy of Causal Evidence

1. **Randomized Controlled Trial (A/B Test):** Gold standard — randomization breaks all arrows into treatment $X$.
2. **Quasi-Experiments** (when randomization is impossible or unethical): Difference-in-Differences (DiD), Regression Discontinuity (RDD), Instrumental Variables (IV), Propensity Score Matching.
3. **Observational Correlation:** Useful for generating hypotheses and prediction — dangerous for claiming *"X caused Y"*.

---

## 6. Runnable Lab

```bash
MPLBACKEND=Agg python src/lab03_ab_testing_and_statistics.py
```

What [`src/lab03_ab_testing_and_statistics.py`](../src/lab03_ab_testing_and_statistics.py) demonstrates and verifies:
- Compares a two-proportion z-test with a non-parametric permutation test and bootstrap 95% CI on a realistic conversion experiment.
- Plots a statistical power curve across sample sizes for multiple MDE targets.
- Runs a **1,000-trial A/A simulation (zero true effect)** comparing fixed-horizon testing vs. repeated peeking, asserting `peeking_fpr > 0.15` while `0.025 < fixed_fpr < 0.08`.

![A/B Testing Power & Peeking Inflation](../outputs/lab03_ab_testing_peeking.png)

---

## 7. Hands-On Exercises

1. **Sample Size Calculator:** Write a Python function calculating required visitors per variant for baseline conversion rates of `1%`, `5%`, and `20%` and relative lifts of `5%`, `10%`, and `20%`.
2. **Permutation Test from Scratch:** Given two arrays `control` and `treatment` (skewed revenue data), write a 10,000-shuffle permutation test for the difference in *medians* (where a t-test fails!).
3. **Multiple Testing Simulation:** Simulate 20 independent A/A tests (`p_A = p_B = 0.05`). Confirm how often *at least one* falsely hits $p < 0.05$ (`1 - 0.95^20 ≈ 64%`), then apply Bonferroni and Benjamini-Hochberg.
4. **LLM Eval Application:** Suppose Prompt A passes 68/100 eval cases and Prompt B passes 76/100 eval cases on the *same* 100 prompts. Why should you use a **paired** test (McNemar's test) rather than treating the two sets of 100 as independent samples?

---

## Mastery Checklist

- [ ] I can compute and correctly interpret a 95% confidence interval and a bootstrap CI.
- [ ] I know what a p-value *actually* means and never confuse statistical with practical significance.
- [ ] I can choose an appropriate test (Welch's t, Mann-Whitney, Chi-square, z-test, permutation test).
- [ ] I can explain why peeking inflates false positives, why SRM invalidates tests, and how to handle multiple comparisons.
- [ ] I can identify confounders, mediators, and colliders on a simple causal DAG.

---

[← Module 03: Data Analysis & EDA](03_data_analysis_and_wrangling.md) | [README](../README.md) | [Next: Module 05 — ML Foundations & Supervised Learning →](05_ml_foundations_and_supervised_learning.md) | [Español](es/04_statistical_thinking_and_experimentation.md)
