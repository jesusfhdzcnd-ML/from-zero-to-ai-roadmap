"""Lab 05: Imbalanced Classification, Ensembles, Calibration & Threshold Optimization.

Builds a realistic imbalanced tabular dataset (~5% positive class, mixed numeric &
categorical features, missing values) and compares three leak-free Pipelines:
  1. LogisticRegression
  2. RandomForestClassifier
  3. HistGradientBoostingClassifier

Verifies and plots:
- ROC-AUC vs. PR-AUC (Average Precision) under severe class imbalance.
- Probability calibration (reliability curves & Brier scores).
- Expected business profit across decision thresholds under asymmetric costs.

Output: outputs/lab05_ensembles_calibration.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "lab05_ensembles_calibration.png"


def make_realistic_tabular(seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    X_raw, y = make_classification(
        n_samples=6000,
        n_features=12,
        n_informative=7,
        n_redundant=2,
        n_clusters_per_class=2,
        weights=[0.95, 0.05],
        flip_y=0.01,
        class_sep=1.25,
        random_state=seed,
    )
    num_cols = [f"num_{i}" for i in range(10)]
    df = pd.DataFrame(X_raw[:, :10], columns=num_cols)

    # Convert 2 signals into realistic categorical columns
    df["plan_tier"] = pd.qcut(X_raw[:, 10], q=3, labels=["basic", "plus", "enterprise"]).astype(str)
    df["channel"] = pd.qcut(X_raw[:, 11], q=4, labels=["web", "mobile", "partner", "direct"]).astype(str)
    cat_cols = ["plan_tier", "channel"]

    # Inject realistic missing values in numeric columns (higher missingness on positives for one col)
    for col in ["num_0", "num_3", "num_7"]:
        mask = rng.random(len(df)) < 0.08
        df.loc[mask, col] = np.nan
    mnar_mask = (rng.random(len(df)) < np.where(y == 1, 0.25, 0.04))
    df.loc[mnar_mask, "num_2"] = np.nan

    return df, y, num_cols, cat_cols


def build_models(num_cols: list[str], cat_cols: list[str]) -> dict[str, Pipeline]:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

    return {
        "Logistic Regression": Pipeline([
            ("prep", prep),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("prep", prep),
            ("clf", RandomForestClassifier(
                n_estimators=220,
                max_depth=12,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", prep),
            ("clf", HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.06,
                max_depth=5,
                random_state=42,
            )),
        ]),
    }


def main() -> None:
    df, y, num_cols, cat_cols = make_realistic_tabular(seed=42)
    pos_rate = float(y.mean())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models(num_cols, cat_cols)

    colors = {
        "Logistic Regression": "#457b9d",
        "Random Forest": "#2a9d8f",
        "HistGradientBoosting": "#e63946",
    }

    results = {}
    for name, pipe in models.items():
        probs = cross_val_predict(pipe, df, y, cv=cv, method="predict_proba")[:, 1]
        roc = float(roc_auc_score(y, probs))
        ap = float(average_precision_score(y, probs))
        brier = float(brier_score_loss(y, probs))
        results[name] = {"probs": probs, "roc": roc, "ap": ap, "brier": brier}

    # Assertions: ensembles clearly outperform random baseline PR-AUC (pos_rate ~ 0.05)
    assert results["HistGradientBoosting"]["ap"] > pos_rate * 5.0
    assert results["Random Forest"]["ap"] > pos_rate * 4.5
    assert results["HistGradientBoosting"]["ap"] > results["Logistic Regression"]["ap"]

    # Expected business savings curve vs. baseline (flagging nobody)
    # Catching a true positive saves $500; a false alarm costs $25.
    benefit_tp = 500.0
    cost_fp = 25.0
    thresholds = np.linspace(0.01, 0.90, 180)

    def net_value(probs: np.ndarray, t: float) -> float:
        preds = probs >= t
        tp = float(np.sum(preds & (y == 1)))
        fp = float(np.sum(preds & (y == 0)))
        return tp * benefit_tp - fp * cost_fp

    hgb_probs = results["HistGradientBoosting"]["probs"]
    val_at_050 = net_value(hgb_probs, 0.50)
    hgb_curve = np.array([net_value(hgb_probs, t) for t in thresholds])
    best_idx = int(np.argmax(hgb_curve))
    best_t = float(thresholds[best_idx])
    best_val = float(hgb_curve[best_idx])
    assert best_val > val_at_050, "Cost-aware threshold must outperform default 0.50 threshold"

    # Plot 2x2 publication-style figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=150)

    # Panel A: ROC Curves
    ax = axes[0, 0]
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y, res["probs"])
        ax.plot(fpr, tpr, lw=2.1, color=colors[name], label=f"{name} (AUC={res['roc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1.1, label="Random (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("A. ROC Curves (Can Look Optimistic When Imbalanced)")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Precision-Recall Curves
    ax = axes[0, 1]
    for name, res in results.items():
        prec, rec, _ = precision_recall_curve(y, res["probs"])
        ax.plot(rec, prec, lw=2.1, color=colors[name], label=f"{name} (PR-AUC={res['ap']:.3f})")
    ax.axhline(pos_rate, color="black", ls=":", lw=1.2, label=f"Random baseline ({pos_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("B. Precision-Recall Curves (Truth Teller at 5% Prevalence)")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Calibration / Reliability Diagram
    ax = axes[1, 0]
    ax.plot([0, 1], [0, 1], "k:", lw=1.2, label="Perfect calibration")
    for name, res in results.items():
        frac_pos, mean_pred = calibration_curve(y, res["probs"], n_bins=8, strategy="uniform")
        ax.plot(
            mean_pred,
            frac_pos,
            "o-",
            lw=2.0,
            markersize=4.5,
            color=colors[name],
            label=f"{name} (Brier={res['brier']:.4f})",
        )
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Frequency")
    ax.set_title("C. Reliability Diagram (Probability Calibration)")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: Expected Business Value vs Decision Threshold
    ax = axes[1, 1]
    for name, res in results.items():
        curve = np.array([net_value(res["probs"], t) for t in thresholds]) / 1000.0
        ax.plot(thresholds, curve, lw=2.1, color=colors[name], label=name)
    ax.axvline(0.50, color="gray", ls="--", lw=1.4, label=f"Default t=0.50 (\\${val_at_050/1000:.1f}k)")
    ax.axvline(best_t, color="#e63946", ls=":", lw=1.8, label=f"Optimal t={best_t:.2f} (\\${best_val/1000:.1f}k)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Decision Threshold (Flag if p ≥ t)")
    ax.set_ylabel("Net Value ($ Thousands)")
    ax.set_title(r"D. Expected Value vs. Threshold (TP=\$500, FP=-\$25)")
    ax.legend(fontsize=8.0, loc="lower right")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Lab 05: Imbalanced Tabular Pipelines, Ensembles, Calibration & Cost Thresholding",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)

    summary = " | ".join(f"{n}: PR-AUC={r['ap']:.3f}, Brier={r['brier']:.4f}" for n, r in results.items())
    print(f"[lab05] PASS | {summary} | opt_t={best_t:.2f} (${best_val/1000:.1f}k vs ${val_at_050/1000:.1f}k) | saved={OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
