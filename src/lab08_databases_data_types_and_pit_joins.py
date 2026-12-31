"""Lab 08: Databases (SQLite), Point-in-Time Joins & Data Type Traps.

Offline, self-contained lab using Python's built-in sqlite3 + NumPy/Pandas/scikit-learn
verifying four core database & data-type principles:
  1. SQL Fan-Out Join Trap & Three-Valued NULL Logic:
       - Joining 1:N orders and 1:M tickets directly inflates total revenue massively.
       - Pre-aggregating each child table in CTEs restores exact revenue (<1e-6 error).
       - NOT IN (subquery containing NULL) returns 0 rows vs. NOT EXISTS returning true set.
  2. Point-in-Time (ASOF) SQL Join vs. Temporal Leakage:
       - Leaky full-history SQL aggregation steals post-as_of_day churn drop, inflating AUC.
       - Strict `tx_day < as_of_day` SQL join measures honest predictive signal.
  3. Cyclical Time Encoding:
       - Midnight wrap-around breaks raw integer `hour` (0..23) linear regression.
       - sin/cos encoding recovers strong R^2 (>0.85).
  4. Compositional Simplex Trap:
       - Dividing 3 independent positive count columns by row sum induces a strong
         spurious negative correlation (r < -0.35)!

Output: outputs/lab08_databases_pit_joins.png
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "lab08_databases_pit_joins.png"


def demo_sql_fanout_and_nulls() -> tuple[float, float, float, int, int]:
    """Demonstrate 1:N:M fan-out revenue inflation and SQL 3-valued NULL logic."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE users (
            user_id INTEGER PRIMARY KEY,
            plan TEXT NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            amount_cents INTEGER NOT NULL CHECK (amount_cents >= 0),
            promo_code TEXT,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
        CREATE TABLE support_tickets (
            ticket_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            severity INTEGER NOT NULL CHECK (severity BETWEEN 1 AND 5),
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
        CREATE INDEX idx_orders_user ON orders(user_id);
        CREATE INDEX idx_tickets_user ON support_tickets(user_id);
        """
    )

    users = [(1, "pro"), (2, "free"), (3, "pro"), (4, "enterprise"), (5, "free")]
    orders = [
        (101, 1, 10000, "SAVE10"),
        (102, 1, 12000, None),
        (103, 1, 8000, "SAVE10"),
        (104, 3, 25000, None),
        (105, 3, 15000, "VIP20"),
        (106, 4, 50000, None),
        (107, 4, 40000, "ENT"),
    ]
    tickets = [
        (1, 1, 2), (2, 1, 3), (3, 1, 1), (4, 1, 4),
        (5, 3, 5), (6, 3, 2), (7, 3, 3),
        (8, 4, 1), (9, 4, 2), (10, 4, 4), (11, 4, 3), (12, 4, 2),
    ]
    cur.executemany("INSERT INTO users VALUES (?, ?)", users)
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    cur.executemany("INSERT INTO support_tickets VALUES (?, ?, ?)", tickets)

    # Exact ground truth from orders table alone
    true_rev = cur.execute("SELECT SUM(amount_cents) / 100.0 FROM orders").fetchone()[0]

    # WRONG: direct 1:N JOIN 1:M fan-out!
    naive_rev = cur.execute(
        """
        SELECT SUM(o.amount_cents) / 100.0
        FROM users u
        LEFT JOIN orders o ON u.user_id = o.user_id
        LEFT JOIN support_tickets t ON u.user_id = t.user_id
        """
    ).fetchone()[0]

    # RIGHT: pre-aggregate each child table to user_id grain inside CTEs first!
    cte_rev = cur.execute(
        """
        WITH user_orders AS (
            SELECT user_id, SUM(amount_cents) AS spend_cents
            FROM orders
            GROUP BY user_id
        ),
        user_tickets AS (
            SELECT user_id, COUNT(*) AS n_tickets
            FROM support_tickets
            GROUP BY user_id
        )
        SELECT SUM(COALESCE(o.spend_cents, 0)) / 100.0
        FROM users u
        LEFT JOIN user_orders o ON u.user_id = o.user_id
        LEFT JOIN user_tickets t ON u.user_id = t.user_id
        """
    ).fetchone()[0]

    # Three-valued NULL logic: NOT IN with NULL returns 0 rows vs. NOT EXISTS!
    not_in_count = cur.execute(
        """
        SELECT COUNT(*) FROM users
        WHERE user_id NOT IN (
            SELECT CASE WHEN promo_code IS NULL THEN NULL ELSE user_id END FROM orders
        )
        """
    ).fetchone()[0]
    not_exists_count = cur.execute(
        """
        SELECT COUNT(*) FROM users u
        WHERE NOT EXISTS (
            SELECT 1 FROM orders o WHERE o.user_id = u.user_id AND o.promo_code IS NOT NULL
        )
        """
    ).fetchone()[0]

    # Verify COUNT(*) vs COUNT(nullable_col)
    total_orders, non_null_promos = cur.execute(
        "SELECT COUNT(*), COUNT(promo_code) FROM orders"
    ).fetchone()
    assert total_orders == 7 and non_null_promos == 4

    conn.close()
    assert naive_rev > true_rev * 1.5, f"Expected naive fan-out inflation, got {naive_rev} vs {true_rev}"
    assert abs(cte_rev - true_rev) < 1e-6, f"CTE sum mismatch: {cte_rev} vs {true_rev}"
    assert not_in_count == 0 and not_exists_count == 2, (
        f"Expected NOT IN=0 and NOT EXISTS=2, got {not_in_count}, {not_exists_count}"
    )
    return float(true_rev), float(naive_rev), float(cte_rev), int(not_in_count), int(not_exists_count)


def demo_pit_sql_leakage(seed: int = 42) -> tuple[float, float, float, float]:
    """Compare leaky full-history SQL features vs. strict Point-in-Time (ASOF) SQL."""
    rng = np.random.default_rng(seed)
    n_users = 600
    as_of_day = 60
    total_days = 90

    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE checkpoints (
            user_id INTEGER PRIMARY KEY,
            as_of_day INTEGER NOT NULL,
            churned INTEGER NOT NULL
        );
        CREATE TABLE transactions (
            tx_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            tx_day INTEGER NOT NULL,
            amount_usd REAL NOT NULL
        );
        CREATE INDEX idx_tx_user_day ON transactions(user_id, tx_day);
        """
    )

    checkpoints = []
    tx_rows = []
    for uid in range(1, n_users + 1):
        # Moderate genuine pre-as_of difference (subtle drop in prior activity)
        churned = int(rng.random() < 0.35)
        checkpoints.append((uid, as_of_day, churned))

        # Pre-cutoff transactions (moderate overlapping signal)
        n_pre = int(rng.poisson(5.2 if churned == 1 else 7.8))
        pre_days = rng.integers(30, as_of_day, size=n_pre)
        pre_amts = np.exp(rng.normal(np.log(35.0 if churned == 1 else 42.0), 0.55, size=n_pre))
        for d, a in zip(pre_days, pre_amts):
            tx_rows.append((uid, int(d), float(round(a, 2))))

        # Post-cutoff transactions (FUTURE! Churners sharply stop spending after day 60!)
        n_post = int(rng.poisson(1.2 if churned == 1 else 7.6))
        post_days = rng.integers(as_of_day, total_days, size=n_post)
        post_amts = np.exp(rng.normal(np.log(25.0 if churned == 1 else 42.0), 0.55, size=n_post))
        for d, a in zip(post_days, post_amts):
            tx_rows.append((uid, int(d), float(round(a, 2))))

    cur.executemany("INSERT INTO checkpoints VALUES (?, ?, ?)", checkpoints)
    cur.executemany("INSERT INTO transactions (user_id, tx_day, amount_usd) VALUES (?, ?, ?)", tx_rows)

    # WRONG: aggregates ALL transactions including future days >= as_of_day!
    df_leaky = pd.read_sql_query(
        """
        SELECT
            c.user_id,
            c.churned,
            COALESCE(COUNT(t.tx_id), 0) AS tx_count,
            COALESCE(SUM(t.amount_usd), 0.0) AS total_spend,
            COALESCE(AVG(t.amount_usd), 0.0) AS avg_spend
        FROM checkpoints c
        LEFT JOIN transactions t ON t.user_id = c.user_id
        GROUP BY c.user_id, c.churned
        ORDER BY c.user_id
        """,
        conn,
    )

    # RIGHT: strict Point-in-Time (ASOF) constraint t.tx_day < c.as_of_day!
    df_pit = pd.read_sql_query(
        """
        SELECT
            c.user_id,
            c.churned,
            COALESCE(COUNT(t.tx_id), 0) AS tx_count,
            COALESCE(SUM(t.amount_usd), 0.0) AS total_spend,
            COALESCE(AVG(t.amount_usd), 0.0) AS avg_spend
        FROM checkpoints c
        LEFT JOIN transactions t
            ON t.user_id = c.user_id
            AND t.tx_day < c.as_of_day
        GROUP BY c.user_id, c.churned
        ORDER BY c.user_id
        """,
        conn,
    )
    conn.close()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    feats = ["tx_count", "total_spend", "avg_spend"]

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
    leaky_scores = cross_val_score(pipe, df_leaky[feats], df_leaky["churned"], cv=cv, scoring="roc_auc")
    pit_scores = cross_val_score(pipe, df_pit[feats], df_pit["churned"], cv=cv, scoring="roc_auc")

    leaky_auc, leaky_std = float(leaky_scores.mean()), float(leaky_scores.std())
    pit_auc, pit_std = float(pit_scores.mean()), float(pit_scores.std())
    assert leaky_auc > pit_auc + 0.08, (
        f"Expected leaky SQL AUC ({leaky_auc:.3f}) to beat PIT SQL AUC ({pit_auc:.3f}) by >0.08"
    )
    assert 0.62 < pit_auc < 0.88, f"Expected honest PIT SQL AUC in (0.62, 0.88), got {pit_auc:.3f}"
    return leaky_auc, leaky_std, pit_auc, pit_std


def demo_cyclical_time(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Show raw integer hour failing at midnight wrap-around vs. sin/cos encoding."""
    rng = np.random.default_rng(seed)
    hours = rng.uniform(0.0, 24.0, size=320)
    # Periodic demand peaking at midnight (hour 0 == hour 24!)
    y = 50.0 + 30.0 * np.cos(2.0 * np.pi * (hours - 0.5) / 24.0) + rng.normal(0.0, 4.5, size=len(hours))

    X_raw = hours.reshape(-1, 1)
    X_cyc = np.column_stack([
        np.sin(2.0 * np.pi * hours / 24.0),
        np.cos(2.0 * np.pi * hours / 24.0),
    ])

    raw_model = Ridge(alpha=1.0).fit(X_raw, y)
    cyc_model = Ridge(alpha=1.0).fit(X_cyc, y)
    r2_raw = float(r2_score(y, raw_model.predict(X_raw)))
    r2_cyc = float(r2_score(y, cyc_model.predict(X_cyc)))
    assert r2_cyc > r2_raw + 0.25 and r2_cyc > 0.85, (
        f"Cyclical encoding should crush raw hour: r2_cyc={r2_cyc:.3f}, r2_raw={r2_raw:.3f}"
    )

    h_grid = np.linspace(0.0, 24.0, 240)
    y_raw_pred = raw_model.predict(h_grid.reshape(-1, 1))
    y_cyc_pred = cyc_model.predict(np.column_stack([
        np.sin(2.0 * np.pi * h_grid / 24.0),
        np.cos(2.0 * np.pi * h_grid / 24.0),
    ]))
    return hours, y, h_grid, np.vstack([y_raw_pred, y_cyc_pred]), r2_raw, r2_cyc


def demo_compositional_simplex(seed: int = 42) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Prove closure on independent counts induces spurious negative correlation."""
    rng = np.random.default_rng(seed)
    n = 500
    # 3 completely INDEPENDENT positive counts!
    counts = np.exp(rng.normal(loc=4.0, scale=0.85, size=(n, 3)))
    corr_raw = float(np.corrcoef(counts[:, 0], counts[:, 1])[0, 1])

    # Close rows to proportions summing to 1.0 (simplex)
    props = counts / counts.sum(axis=1, keepdims=True)
    corr_prop = float(np.corrcoef(props[:, 0], props[:, 1])[0, 1])

    # Centered Log-Ratio (CLR) transform into unconstrained Euclidean coordinates
    gmean = np.exp(np.mean(np.log(props), axis=1, keepdims=True))
    clr = np.log(props / gmean)
    corr_clr = float(np.corrcoef(clr[:, 0], clr[:, 1])[0, 1])

    assert abs(corr_raw) < 0.12, f"Raw independent counts should be near 0 corr, got {corr_raw:.3f}"
    assert corr_prop < -0.35, f"Closed simplex should show spurious negative corr <-0.35, got {corr_prop:.3f}"
    return counts, props, corr_raw, corr_prop, corr_clr


def main() -> None:
    true_rev, naive_rev, cte_rev, not_in_n, not_exists_n = demo_sql_fanout_and_nulls()
    leaky_auc, leaky_std, pit_auc, pit_std = demo_pit_sql_leakage(seed=42)
    hours, y_cyc, h_grid, preds, r2_raw, r2_cyc = demo_cyclical_time(seed=42)
    counts, props, corr_raw, corr_prop, corr_clr = demo_compositional_simplex(seed=42)

    # Plot 2x2 publication-style figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=150)

    # Panel A: SQL Fan-Out Join Trap
    ax = axes[0, 0]
    labels_a = ["True Revenue\n(orders table)", "Naive 1:N:M Join\n(FAN-OUT BUG)", "CTE Pre-Agg\n(FIXED)"]
    vals_a = [true_rev, naive_rev, cte_rev]
    colors_a = ["#457b9d", "#e63946", "#2a9d8f"]
    bars = ax.bar(labels_a, vals_a, color=colors_a, edgecolor="black", alpha=0.88, width=0.56)
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + naive_rev * 0.03, f"\\${v:,.0f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, naive_rev * 1.18)
    ax.set_ylabel("Reported Revenue (USD)")
    ax.set_title(f"A. SQL Fan-Out Trap (NOT IN={not_in_n} vs NOT EXISTS={not_exists_n})")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Point-in-Time (ASOF) SQL Join vs Leaky Future Join
    ax = axes[0, 1]
    labels_b = ["Leaky SQL Join\n(All Transactions)", "Point-in-Time SQL\n(tx_day < as_of_day)"]
    means_b = [leaky_auc, pit_auc]
    stds_b = [leaky_std, pit_std]
    bars_b = ax.bar(labels_b, means_b, yerr=stds_b, capsize=6, color=["#e63946", "#2a9d8f"], edgecolor="black", alpha=0.88, width=0.50)
    for b, m, s in zip(bars_b, means_b, stds_b):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.025, f"{m:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.axhline(0.50, color="black", ls="--", lw=1.1, label="Random baseline (0.50)")
    ax.set_ylim(0.40, 1.09)
    ax.set_ylabel("5-Fold CV ROC-AUC")
    ax.set_title("B. Temporal Leakage in SQL Feature Engineering")
    ax.legend(fontsize=8.2, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Cyclical Time Data Type
    ax = axes[1, 0]
    ax.scatter(hours, y_cyc, s=16, alpha=0.45, color="#457b9d", edgecolor="none", label="Observed signal")
    ax.plot(h_grid, preds[0], color="#e63946", lw=2.2, ls="--", label=f"Raw hour 0–23 (R²={r2_raw:.2f})")
    ax.plot(h_grid, preds[1], color="#2a9d8f", lw=2.4, label=f"sin/cos cyclical (R²={r2_cyc:.2f})")
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Hour of Day (Midnight = 0 and 24)")
    ax.set_ylabel("Target Value")
    ax.set_title("C. Cyclical Data Type: Raw Integer Fails at Midnight")
    ax.legend(fontsize=8.2, loc="upper center")
    ax.grid(alpha=0.25)

    # Panel D: Compositional Simplex Trap (Closed Proportions)
    ax = axes[1, 1]
    ax.scatter(props[:, 0] * 100, props[:, 1] * 100, s=16, alpha=0.52, color="#9467bd", edgecolor="white", lw=0.2)
    m_fit, b_fit = np.polyfit(props[:, 0] * 100, props[:, 1] * 100, 1)
    xs = np.linspace(0, props[:, 0].max() * 100, 50)
    ax.plot(xs, m_fit * xs + b_fit, color="#e63946", lw=2.2, label=f"Closed simplex fit (r={corr_prop:.2f})")
    ax.plot([], [], " ", label=f"Independent raw counts: r={corr_raw:.2f}")
    ax.plot([], [], " ", label=f"After CLR transform: r={corr_clr:.2f}")
    ax.set_xlabel("Component 1 Share (%)")
    ax.set_ylabel("Component 2 Share (%)")
    ax.set_title("D. Compositional Trap: Spurious Negative Correlation")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Lab 08: SQL Integrity, Point-in-Time Joins & Special Data Type Traps",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(
        f"[lab08] PASS | fanout(true=${true_rev:.0f}, naive=${naive_rev:.0f}, cte=${cte_rev:.0f}) | "
        f"null_logic(NOT_IN={not_in_n}, NOT_EXISTS={not_exists_n}) | "
        f"sql_auc(leaky={leaky_auc:.3f}, pit={pit_auc:.3f}) | "
        f"cyclical_r2(raw={r2_raw:.2f}, sincos={r2_cyc:.2f}) | "
        f"comp_r(raw={corr_raw:.2f}, closed={corr_prop:.2f}, clr={corr_clr:.2f}) | "
        f"saved={OUTPUT_PATH.name}"
    )


if __name__ == "__main__":
    main()
