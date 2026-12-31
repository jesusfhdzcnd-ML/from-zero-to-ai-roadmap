"""Lab 04: Bias-Variance Tradeoff & The Data Leakage Trap.

Demonstrates and verifies two foundational ML laws:
1. Bias-Variance U-curve: Polynomial degrees 1..12 on noisy sine data show
   underfitting (degree 1), optimal sweet spot, and severe overfitting (degree 12).
   Ridge regularization stabilizes high-degree fits.
2. Data Leakage Trap: On pure random noise (n=200, p=2000; true accuracy = 50%),
   selecting the top 20 features BEFORE cross-validation fabricates >75% fake accuracy.
   Putting SelectKBest INSIDE a scikit-learn Pipeline restores honest ~50% accuracy.

Output: outputs/lab04_bias_variance_leakage.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "lab04_bias_variance_leakage.png"


def main() -> None:
    rng = np.random.default_rng(42)

    # ---- PART A: Bias-Variance Tradeoff ----
    n_train, n_val = 28, 300
    x_train = np.sort(rng.uniform(0.0, 1.0, size=n_train))
    y_train = np.sin(2.0 * np.pi * x_train) + rng.normal(scale=0.25, size=n_train)
    x_val = np.linspace(0.0, 1.0, n_val)
    y_val_true = np.sin(2.0 * np.pi * x_val)
    y_val = y_val_true + rng.normal(scale=0.25, size=n_val)

    degrees = list(range(1, 13))
    train_mse = []
    val_mse = []
    ridge_val_mse = []

    for d in degrees:
        ols = Pipeline([
            ("pre_scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=d, include_bias=False)),
            ("scale", StandardScaler()),
            ("reg", LinearRegression()),
        ])
        ols.fit(x_train[:, None], y_train)
        train_mse.append(mean_squared_error(y_train, ols.predict(x_train[:, None])))
        val_mse.append(mean_squared_error(y_val, ols.predict(x_val[:, None])))

        ridge = Pipeline([
            ("pre_scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=d, include_bias=False)),
            ("scale", StandardScaler()),
            ("reg", Ridge(alpha=0.1)),
        ])
        ridge.fit(x_train[:, None], y_train)
        ridge_val_mse.append(mean_squared_error(y_val, ridge.predict(x_val[:, None])))

    best_deg_idx = int(np.argmin(val_mse))
    best_deg = degrees[best_deg_idx]
    assert val_mse[best_deg_idx] < val_mse[0], "Optimal polynomial must beat underfit degree 1"
    assert val_mse[best_deg_idx] < val_mse[-1], "Optimal polynomial must beat overfit degree 12"
    assert ridge_val_mse[-1] < val_mse[-1], "Ridge should reduce validation MSE at degree 12"

    # Fit example curves for panel A
    curves = {}
    for d in (1, best_deg, 12):
        pipe = Pipeline([
            ("pre_scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=d, include_bias=False)),
            ("scale", StandardScaler()),
            ("reg", LinearRegression()),
        ])
        pipe.fit(x_train[:, None], y_train)
        curves[d] = pipe.predict(x_val[:, None])

    # ---- PART B: Data Leakage on PURE RANDOM NOISE ----
    n_samples, n_features = 200, 2000
    X_noise = rng.normal(size=(n_samples, n_features))
    y_noise = rng.integers(0, 2, size=n_samples)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # WRONG: Feature selection fitted on the FULL dataset before CV!
    selector_leaky = SelectKBest(score_func=f_classif, k=20)
    X_leaky = selector_leaky.fit_transform(X_noise, y_noise)
    leaky_scores = cross_val_score(LogisticRegression(max_iter=1000), X_leaky, y_noise, cv=cv, scoring="accuracy")

    # RIGHT: Feature selection wrapped INSIDE Pipeline so each fold selects independently!
    honest_pipe = Pipeline([
        ("select", SelectKBest(score_func=f_classif, k=20)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    honest_scores = cross_val_score(honest_pipe, X_noise, y_noise, cv=cv, scoring="accuracy")

    leaky_acc = float(leaky_scores.mean())
    honest_acc = float(honest_scores.mean())
    assert leaky_acc > 0.75, f"Expected leaky CV to create fake high accuracy >0.75, got {leaky_acc:.3f}"
    assert 0.35 < honest_acc < 0.65, f"Expected honest CV near 0.50 coin flip, got {honest_acc:.3f}"

    # Plot 3-panel publication-style figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=150)

    # Panel A: Model complexity fits
    ax = axes[0]
    ax.scatter(x_train, y_train, color="black", s=24, alpha=0.8, zorder=5, label="Noisy train (n=28)")
    ax.plot(x_val, y_val_true, color="gray", lw=2.0, ls=":", label="True sin(2πx)")
    ax.plot(x_val, curves[1], color="#1f77b4", lw=1.8, label="Degree 1 (Underfit)")
    ax.plot(x_val, curves[best_deg], color="#2ca02c", lw=2.2, label=f"Degree {best_deg} (Sweet Spot)")
    ax.plot(x_val, np.clip(curves[12], -2.5, 2.5), color="#d62728", lw=1.5, ls="--", label="Degree 12 (Overfit)")
    ax.set_ylim(-2.0, 2.0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("A. Underfitting vs. Overfitting")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.2)

    # Panel B: Bias-Variance U-Curve
    ax = axes[1]
    ax.plot(degrees, train_mse, "o-", color="#1f77b4", lw=2, markersize=4, label="Train MSE (OLS)")
    ax.plot(degrees, val_mse, "s-", color="#d62728", lw=2, markersize=4, label="Validation MSE (OLS)")
    ax.plot(degrees, ridge_val_mse, "^--", color="#2ca02c", lw=2, markersize=4.5, label="Validation MSE (Ridge α=0.1)")
    ax.set_yscale("log")
    ax.set_xticks(degrees)
    ax.set_xlabel("Polynomial Degree")
    ax.set_ylabel("MSE (log scale)")
    ax.set_title("B. Bias-Variance Curve & Ridge Rescue")
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel C: Data Leakage Fake Accuracy
    ax = axes[2]
    labels = ["Leaky CV\n(Select Before Split)", "Honest Pipeline CV\n(Select Inside Fold)"]
    means = [leaky_acc * 100, honest_acc * 100]
    stds = [leaky_scores.std() * 100, honest_scores.std() * 100]
    bars = ax.bar(labels, means, yerr=stds, capsize=6, color=["#d62728", "#2ca02c"], edgecolor="black", alpha=0.88, width=0.52)
    ax.axhline(50.0, color="black", ls="--", lw=1.3, label="True accuracy on pure noise (50%)")
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 2.5, f"{m:.1f}%", ha="center", fontweight="bold", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_ylabel("5-Fold CV Accuracy (%)")
    ax.set_title("C. Leakage Creates Signal Out of Pure Noise")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Lab 04: Generalization, Bias-Variance Tradeoff & Data Leakage",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(
        f"[lab04] PASS | best_deg={best_deg} | deg12_val_ols={val_mse[-1]:.3f} -> ridge={ridge_val_mse[-1]:.3f} | "
        f"leaky_acc={leaky_acc:.3f} vs honest_acc={honest_acc:.3f} | saved={OUTPUT_PATH.name}"
    )


if __name__ == "__main__":
    main()
