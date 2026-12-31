[← Start Here](00_why_data_and_ml_first.md) | [README](../README.md) | [Next: Module 01B — Databases & Data Types →](01b_databases_and_data_types.md) | [Español](es/01_python_and_developer_foundations.md)

# Module 01: Python, SQL & Software Engineering Foundations

Before you analyze a single dataset or fit a model, you need three practical tools that every data analyst, ML engineer, and AI researcher uses daily:

1. **Python** — the lingua franca of data science, ML, and AI.
2. **SQL** — how you actually extract data from real companies (data rarely arrives as a tidy CSV).
3. **Git & Engineering Hygiene** — how you version, reproduce, and share your work like a professional.

---

## 1. Python Essentials for Data & ML

You do not need to memorize every corner of Python's standard library. You *do* need effortless fluency in the building blocks below.

### 1.1 Core Data Structures & When to Use Them

| Type | Ordered | Mutable | Key ML / Data Use Case |
| :--- | :--- | :--- | :--- |
| `list` | Yes | Yes | Sequences of records, metric histories, feature names |
| `tuple` | Yes | No | Fixed shapes `(n_rows, n_cols)`, returning multiple values |
| `dict` | Yes (3.7+) | Yes | Hyperparameter configs, label mappings, JSON records |
| `set` | No | Yes | Deduplicating IDs, checking train/test ID overlap |

**Pro Tip — Check for ID leakage with sets:**

```python
train_ids = {"u1", "u2", "u3"}
test_ids = {"u3", "u4", "u5"}
overlap = train_ids & test_ids
assert not overlap, f"Data leakage detected! Overlapping IDs: {overlap}"
```

### 1.2 Comprehensions, Functions & Type Hints

Write small, pure functions with clear type annotations and docstrings. Avoid giant top-to-bottom scripts full of global variables.

```python
from __future__ import annotations


def standardize_column(values: list[float]) -> list[float]:
    """Return z-score standardized values (zero mean, unit population std)."""
    if not values:
        raise ValueError("Input list must not be empty.")
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    std = variance ** 0.5
    if std == 0.0:
        raise ValueError("Cannot standardize a constant column (std == 0).")
    return [(x - mean) / std for x in values]


def filter_outliers(values: list[float], max_abs_z: float = 3.0) -> list[float]:
    """Keep values whose absolute z-score does not exceed max_abs_z."""
    z_scores = standardize_column(values)
    return [x for x, z in zip(values, z_scores) if abs(z) <= max_abs_z]
```

### 1.3 Dataclasses & Light OOP

Almost every ML library (`scikit-learn`, `PyTorch`, `transformers`) uses objects with methods like `.fit()`, `.transform()`, and `.predict()`. Using `@dataclass` keeps configs clean and prevents silent argument bugs:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class SplitConfig:
    test_size: float = 0.2
    random_state: int = 42
    target_col: str = "churn"

    def __post_init__(self) -> None:
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size must be strictly between 0 and 1.")
```

### 1.4 Debugging & Defensive Habits

- **Read tracebacks from the bottom up:** The last line tells you *what* failed; the nearest frame inside your own code tells you *where*.
- **Use `assert` for data invariants:** Verify shapes (`X.shape[0] == len(y)`), absence of unexpected `NaN`s, and value ranges right after loading data.
- **Use `pathlib.Path` instead of string concatenation:** Works cleanly across Windows, macOS, and Linux.
- **Use `logging` instead of noisy `print` spam** once a script grows past a quick experiment.

```python
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
```

### 1.5 Common Python Pitfalls in ML

1. **Mutating input lists/dicts in place** inside helper functions (copy first when needed).
2. **Default mutable arguments:** Never write `def add_item(x, items=[]):` — use `items: list | None = None`.
3. **Floating-point equality:** Never write `a == 0.3` for computed floats; use `math.isclose(a, 0.3, rel_tol=1e-9)` or `np.allclose(...)`.
4. **Silent `zip()` truncation:** `zip(a, b)` stops at the shorter list. In Python 3.10+, pass `strict=True` when lengths must match.

---

## 2. SQL for Data Analysts & ML Engineers

In industry, 80% of tabular ML projects begin with a SQL query against a warehouse (PostgreSQL, BigQuery, Snowflake, DuckDB). Mastering SQL makes you immediately useful.

### 2.1 Logical Execution Order (Not Written Order!)

SQL reads like English, but the database executes clauses in this order:

1. `FROM` / `JOIN` — assemble candidate rows
2. `WHERE` — filter individual rows *before* grouping
3. `GROUP BY` — collapse rows into groups
4. `HAVING` — filter groups *after* aggregation
5. `SELECT` — compute output columns and aliases
6. `WINDOW` functions — compute analytics across related rows
7. `DISTINCT` — remove duplicates
8. `ORDER BY` / `LIMIT` — sort and slice final output

> **Why this matters:** You cannot reference a `SELECT` alias inside `WHERE` because `WHERE` runs first!

### 2.2 Joins Without Accidental Duplication

Always check **join cardinality** (1:1, 1:N, N:M). Joining two tables without checking uniqueness can silently duplicate rows and corrupt revenue totals or ML labels.

| Join Type | Returns | Classic Use Case |
| :--- | :--- | :--- |
| `INNER JOIN` | Only matching keys | Transactions tied to valid active accounts |
| `LEFT JOIN` | All left rows + matches (`NULL` if missing) | All users + their optional purchases (find non-buyers!) |
| `FULL OUTER JOIN` | All rows from both sides | Reconciling two data sources for missing keys |
| `ANTI-JOIN` (`LEFT JOIN ... WHERE r.id IS NULL`) | Left rows with *no* match | Finding customers who never submitted a ticket |

### 2.3 CTEs (`WITH`) for Readable Queries

Common Table Expressions break gnarly nested subqueries into clean, testable steps:

```sql
WITH active_users AS (
    SELECT
        user_id,
        signup_date,
        country
    FROM users
    WHERE signup_date >= DATE '2026-01-01'
      AND is_test_account = FALSE
),
user_revenue AS (
    SELECT
        user_id,
        COUNT(*) AS num_orders,
        SUM(amount_usd) AS total_spend_usd,
        MAX(order_ts) AS last_order_ts
    FROM orders
    WHERE status = 'completed'
    GROUP BY user_id
)
SELECT
    u.user_id,
    u.country,
    COALESCE(r.num_orders, 0) AS num_orders,
    COALESCE(r.total_spend_usd, 0.0) AS total_spend_usd,
    r.last_order_ts
FROM active_users u
LEFT JOIN user_revenue r
    ON u.user_id = r.user_id;
```

### 2.4 Window Functions (Your Superpower for Feature Engineering)

Unlike `GROUP BY`, window functions preserve every row while looking across a partition of rows. They are essential for building **leak-free time-based ML features**:

```sql
SELECT
    user_id,
    order_ts,
    amount_usd,
    -- Rank each user's orders chronologically
    ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_ts) AS order_seq_num,
    -- Prior order value (strictly in the past -> no leakage!)
    LAG(amount_usd, 1) OVER (PARTITION BY user_id ORDER BY order_ts) AS prev_order_usd,
    -- Cumulative spend up to (and excluding) the current order
    SUM(amount_usd) OVER (
        PARTITION BY user_id
        ORDER BY order_ts
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS prior_lifetime_spend_usd
FROM orders
WHERE status = 'completed';
```

Notice `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` — it guarantees the feature at time $t$ **never sees the current or future order**.

---

## 3. Git & GitHub Workflow

Version control protects you from losing work and lets collaborators (and recruiters) inspect how you think.

### Essential Daily Commands

```bash
# Start a repository and check status
git init -b main
git status

# Save a clean snapshot
git add path/to/file.py
git commit -m "Add missing-value audit helper and unit assertions"

# Work safely on a feature branch
git checkout -b feat/baseline-model
git push -u origin feat/baseline-model

# Inspect history cleanly
git log --oneline --graph --decorate -n 10
```

### Repository Hygiene Checklist

- Never commit `.venv/`, `__pycache__/`, API keys, `.env` files, or raw multi-GB datasets.
- Use a `.gitignore` from commit #1.
- Pin dependencies in `requirements.txt` or `pyproject.toml`.
- Write atomic commits with imperative messages (*"Fix date parsing bug"*, not *"stuff"* or *"final_v3_really_final"*).
- Include a clear `README.md` explaining **what** the project solves, **how** to run it, and **what results** you obtained.

---

## 4. Hands-On Exercises

1. **Python Statistics Utility:** Without importing `numpy` or `statistics`, write functions `mean`, `median`, `sample_variance`, `percentile(values, p)`, and `iqr(values)` with type hints and edge-case validation (`ValueError` on empty lists).
2. **CSV Analyzer CLI:** Write a script `csv_summary.py` using Python's built-in `csv` module and `argparse` that takes a file path and prints row count, column names, missing-value count per column, and unique values per column.
3. **SQL Feature Table (DuckDB or SQLite):** Create two tables (`users`, `orders`) in memory using Python's `sqlite3` (or `duckdb`) and write a query computing each customer's:
   - Total completed spend (including `$0` for non-buyers).
   - Days since previous order using `LAG()`.
   - Top 2 customers per country by spend using `DENSE_RANK()`.
4. **Leak-Free Audit Function:** Write a Python function `assert_no_temporal_leakage(train_dates, test_dates)` that raises an assertion error if `max(train_dates) >= min(test_dates)`.
5. **First GitHub Repo:** Initialize a clean repo with `.gitignore`, `requirements.txt`, `README.md`, and your exercises from above. Push it to GitHub using a feature branch and merge a Pull Request into `main`.

---

## Mastery Checklist

- [ ] I can comfortably choose between `list`, `tuple`, `dict`, and `set` and explain why.
- [ ] I can write clean, typed, pure Python functions and read tracebacks without guessing.
- [ ] I understand SQL's logical execution order and can write CTEs, `LEFT JOIN`s, anti-joins, and window functions (`ROW_NUMBER`, `LAG`, rolling frames).
- [ ] I can explain why `UNBOUNDED PRECEDING AND 1 PRECEDING` prevents data leakage in SQL features.
- [ ] I can use Git branches, commits, `.gitignore`, and Pull Requests comfortably.

---

[← Start Here](00_why_data_and_ml_first.md) | [README](../README.md) | [Next: Module 01B — Databases & Data Types →](01b_databases_and_data_types.md) | [Español](es/01_python_and_developer_foundations.md)
