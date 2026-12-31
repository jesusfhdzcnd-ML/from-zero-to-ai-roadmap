[← Module 02: Math for Data & ML](02_math_for_data_and_ml.md) | [README](../README.md) | [Next: Module 04 — Statistical Inference & A/B Testing →](04_statistical_thinking_and_experimentation.md) | [Español](es/03_data_analysis_and_wrangling.md)

# Module 03: Data Analysis, Cleaning & Exploratory Data Analysis (EDA)

Models are rarely the bottleneck in real-world AI projects — **dirty, misunderstood data is**. This module builds the practical skill of turning raw, chaotic tables into trustworthy insights and modeling-ready features using **NumPy**, **Pandas**, **Matplotlib**, and **Seaborn**.

---

## 1. NumPy: Vectorized Thinking

Python loops over millions of numbers are slow because of per-iteration interpreter overhead. NumPy stores homogeneous typed arrays contiguously in memory and executes operations in compiled C.

### 1.1 Shapes, Axes & Broadcasting

Always know the shape of your arrays (`arr.shape`). A classic bug in ML is accidentally adding a `(n,)` vector to an `(n, 1)` column vector — broadcasting turns it into an `(n, n)` matrix and blows up RAM or silently corrupts your loss!

```python
import numpy as np

X = np.array([[10.0, 200.0],
              [20.0, 300.0],
              [30.0, 400.0]])  # shape: (3, 2)

col_mean = X.mean(axis=0)      # shape: (2,)   -> collapse rows
col_std = X.std(axis=0)        # shape: (2,)
X_scaled = (X - col_mean) / col_std  # broadcasting aligns trailing axis!
assert X_scaled.shape == X.shape
```

**Broadcasting rule:** Compare shapes from **right to left**. Two dimensions are compatible if they are equal, or one of them is `1`.

### 1.2 Vectorization Over Loops

```python
# Avoid: slow Python loop
# distances = [((a - b) ** 2).sum() ** 0.5 for a, b in zip(A, B)]

# Prefer: clean vectorized NumPy
distances = np.linalg.norm(A - B, axis=1)
```

---

## 2. Pandas: Idiomatic Data Wrangling

Think of a `DataFrame` as an in-memory typed table with labeled rows and columns.

### 2.1 Core Rules for Bug-Free Pandas

- **Explicit indexing:** Use `.loc[row_filter, col_names]` for labels/booleans and `.iloc[row_pos, col_pos]` for integer positions. Never chain `df[mask]["col"] = value` (triggers copy/view bugs).
- **Method chaining:** Keep transformations readable top-to-bottom.
- **Inspect after every join:** Always check `len(merged)` before and after `.merge(...)` and use `validate="many_to_one"` when you expect unique keys!

```python
import pandas as pd

summary = (
    orders
    .query("status == 'completed' and amount_usd > 0")
    .assign(order_month=lambda d: pd.to_datetime(d["order_ts"]).dt.to_period("M"))
    .groupby(["order_month", "segment"], observed=True)
    .agg(
        revenue=("amount_usd", "sum"),
        orders=("order_id", "nunique"),
        median_order=("amount_usd", "median"),
    )
    .reset_index()
)
```

### 2.2 Mean vs. Median (Skewed Data Warning)

Income, transaction values, session durations, and response latencies are almost always **right-skewed**. A handful of whales or outages pull the mean far away from the typical user. Always report **median + IQR (25th–75th percentiles)** alongside the mean.

---

## 3. Systematic Data Quality Audit

Before plotting pretty charts or fitting a model, run this 6-point audit on *every* new dataset:

1. **Shape & Grain:** What does **one row** represent (one user, one order, one user-day)? Does row count match expectations?
2. **Dtypes & Schema:** Are dates parsed as `datetime64`? Are IDs stored as strings (not floats)? Are numbers accidentally strings with `$` or `,`?
3. **Duplicates:** Are there exact duplicate rows or duplicate primary keys?
4. **Missing Values:** Which columns have `NaN`s, and *why*?
5. **Impossible / Sentinel Values:** Negative ages? Future timestamps? Placeholder codes like `-999`, `0`, or `"N/A"` masquerading as real data?
6. **Target & Segment Sanity:** What is the class balance or target distribution over time? Are there abrupt jumps caused by logging/pipeline bugs?

### 3.1 Missing Data Taxonomy: MCAR, MAR, MNAR

How you handle missing values depends on **the mechanism that caused them**:

| Mechanism | Meaning | Example | Smart Handling |
| :--- | :--- | :--- | :--- |
| **MCAR** (Missing Completely at Random) | Missingness unrelated to any data | Random sensor packet drop | Drop rows (if rare) or simple median/mode imputation |
| **MAR** (Missing at Random) | Missingness depends on *other observed* columns | Older app versions didn't log device RAM | Group-aware / iterative imputation + **missingness indicator flag** |
| **MNAR** (Missing Not at Random) | Missingness depends on the *missing value itself* | High-income users leave "income" blank | **Add a `was_missing` indicator column** — missingness *is* signal! |

> **Critical rule:** Never impute using statistics computed on the *entire* dataset before train/test splitting. Fit imputers on training data only (see Modules 05–06).

### 3.2 Outlier Detection: Do Not Blindly Delete!

Outliers fall into two totally different buckets:
- **Data errors** (age = `999`, height = `-12 cm`) → fix or remove (and document!).
- **Genuine extreme events** (fraudulent transaction of `$50,000`, viral spike) → **never delete blindly!** They are often the exact events you care about predicting.

Robust statistical detectors (do not use raw mean/std, because outliers corrupt them!):
- **IQR Fence:** Flag outside $[Q_1 - 1.5 \cdot \text{IQR}, \; Q_3 + 1.5 \cdot \text{IQR}]$.
- **Modified Z-score (MAD):** Uses median and Median Absolute Deviation:
  $$M_i = \frac{0.6745\,(x_i - \text{median}(x))}{\text{MAD}}, \quad \text{flag if } |M_i| > 3.5$$

---

## 4. The 5-Step Structured EDA Workflow

Randomly making 30 plots wastes time. Walk through these five steps systematically:

1. **Univariate Analysis:** Inspect every single column's distribution (histograms, box/violin plots, log-scale if skewed, top category counts).
2. **Bivariate Analysis:** Compare each feature against the target (grouped boxplots, scatter plots with trendlines, conversion rate by category).
3. **Multivariate & Time Analysis:** Look for interactions, collinearity heatmaps, and drift over time (always plot key metrics by week/month!).
4. **Segmentation:** Slice metrics by key subgroups (region, device, tenure, tier). Averages routinely hide opposing trends!
5. **Hypothesis Generation:** Turn surprises into concrete, testable questions for Module 04 (statistics) and feature ideas for Module 06.

### Effective Visualization Rules

- **Start bar chart y-axes at zero.** Truncated bars exaggerate tiny differences.
- **Label units and sample sizes (`n = ...`).** A `50%` conversion rate on `n = 2` means nothing.
- **Use color purposefully** (highlight the insight; use colorblind-safe palettes like Viridis or Okabe-Ito).
- **Write takeaway titles:** Instead of *"Histogram of Revenue"*, write *"Median Order Value Is $42; Top 5% Drive 38% of Revenue"*.

---

## 5. Analytical Fallacies Every Practitioner Must Spot

1. **Simpson's Paradox:** A trend appears in the *aggregated* data and **reverses completely** inside *every subgroup*!
   - *Classic cause:* A confounding variable (like plan tier, customer tenure, or hospital severity) shifts group proportions between A and B.
   - *You will see this live in `src/lab02_eda_and_data_cleaning.py`!*
2. **Survivorship Bias:** Analyzing only the winners/active customers while ignoring churned or failed records.
3. **Selection Bias:** Drawing conclusions about all users from a self-selected survey or power-user cohort.
4. **Data Drift Disguised as Behavior:** A sudden 20% drop in a metric is more often a broken tracking event than a sudden shift in human psychology.

---

## 6. Runnable Lab

Run the companion lab to inspect a realistic messy dataset audit, cleaning pipeline, and live Simpson's paradox:

```bash
MPLBACKEND=Agg python src/lab02_eda_and_data_cleaning.py
```

What [`src/lab02_eda_and_data_cleaning.py`](../src/lab02_eda_and_data_cleaning.py) demonstrates and verifies:
- Generates a synthetic messy customer table with exact duplicates, missing values (MCAR/MAR), extreme spend outliers, and impossible ages.
- Runs an automated audit & cleaning function and asserts post-cleaning invariants (0 duplicates, valid ranges, missingness indicator preserved).
- Proves quantitatively that **overall** Campaign B looks better than Campaign A while **inside every single customer segment** Campaign A actually wins (Simpson's paradox).

![EDA, Cleaning & Simpson's Paradox](../outputs/lab02_eda_cleaning.png)

---

## 7. Hands-On Exercises

1. **Write a Reusable `audit_dataframe(df)` Function:** Output a summary table showing dtype, missing count, missing %, unique count, min, median, max, and duplicate key count for any Pandas DataFrame.
2. **Robust vs. Naive Outlier Detection:** Inject one extreme outlier (`10000`) into 100 standard normal points. Compare how classic z-score vs. Modified Z-score (MAD) detect it.
3. **Broadcasting Drill:** Given matrix `X` of shape `(100, 5)`, center every column and normalize every *row* to unit $L_2$ norm without any Python loop.
4. **Real Dataset EDA:** Download a public tabular dataset (e.g., Titanic, Ames Housing, or a civic open-data table) and execute the 5-step EDA workflow. Finish with 5 concrete insights and 3 data quality risks.

---

## Mastery Checklist

- [ ] I understand NumPy broadcasting rules and can replace loops with vectorized operations.
- [ ] I use `.loc`/`.iloc`, method chaining, and `merge(..., validate=...)` safely in Pandas.
- [ ] I can run the 6-point data quality audit and distinguish MCAR, MAR, and MNAR missingness.
- [ ] I know when to keep outliers vs. fix data errors, and how to use IQR and MAD.
- [ ] I can explain Simpson's paradox and always segment metrics before making recommendations.

---

[← Module 02: Math for Data & ML](02_math_for_data_and_ml.md) | [README](../README.md) | [Next: Module 04 — Statistical Inference & A/B Testing →](04_statistical_thinking_and_experimentation.md) | [Español](es/03_data_analysis_and_wrangling.md)
