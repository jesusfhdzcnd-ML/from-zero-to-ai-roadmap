"""Lab 02: Data Analysis, Cleaning Audit & Simpson's Paradox.

Generates a messy synthetic customer dataset with:
1. Exact duplicate rows.
2. Impossible / sentinel ages (e.g., -5, 999).
3. Missing income values (MNAR-like: higher spenders leave income blank more often).
4. Extreme legitimate spend outliers (heavy right skew: mean >> median).
5. Genuine Simpson's Paradox: Campaign B beats Campaign A overall, yet Campaign A
   beats Campaign B inside EVERY single customer segment!

Output: outputs/lab02_eda_cleaning.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "lab02_eda_cleaning.png"


def generate_messy_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Deliberately imbalanced campaign allocation across segments -> Simpson's Paradox!
    # Campaign A sent mostly to "Standard" (harder segment); Campaign B mostly to "Premium" (easier segment).
    records = [
        ("Standard", "A", 850, 0.22),
        ("Standard", "B", 150, 0.16),
        ("Premium", "A", 150, 0.72),
        ("Premium", "B", 850, 0.64),
    ]

    rows = []
    cid = 1
    for segment, campaign, count, conv_prob in records:
        converted = rng.binomial(1, conv_prob, size=count)
        age = np.clip(rng.normal(38 if segment == "Standard" else 44, 11, size=count), 18, 82).round()
        base_spend = 45.0 if segment == "Standard" else 160.0
        spend = np.exp(rng.normal(np.log(base_spend), 0.72, size=count))
        income = np.where(segment == "Standard", rng.normal(48, 12, count), rng.normal(115, 25, count))
        income = np.clip(income, 18, 250)

        for i in range(count):
            rows.append(
                {
                    "customer_id": f"C{cid:04d}",
                    "segment": segment,
                    "campaign": campaign,
                    "age": float(age[i]),
                    "income_k": float(np.round(income[i], 1)),
                    "spend_usd": float(np.round(spend[i], 2)),
                    "converted": int(converted[i]),
                }
            )
            cid += 1

    df = pd.DataFrame(rows)

    # Inject MNAR missingness in income (higher spenders omit income more often)
    high_spend_mask = df["spend_usd"] > df["spend_usd"].quantile(0.75)
    miss_prob = np.where(high_spend_mask, 0.42, 0.08)
    miss_mask = rng.random(len(df)) < miss_prob
    df.loc[miss_mask, "income_k"] = np.nan

    # Inject sentinel / impossible ages
    bad_age_idx = rng.choice(df.index, size=18, replace=False)
    df.loc[bad_age_idx[:9], "age"] = -5.0
    df.loc[bad_age_idx[9:], "age"] = 999.0

    # Inject exact duplicate rows
    dup_rows = df.sample(n=35, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    df = raw_df.copy()
    stats = {"raw_rows": len(df)}

    # 1. Deduplicate by exact row / primary key
    before = len(df)
    df = df.drop_duplicates(subset=["customer_id"], keep="first").copy()
    stats["duplicates_removed"] = before - len(df)

    # 2. Replace impossible ages with NaN and impute with segment median
    bad_age_mask = (df["age"] < 18) | (df["age"] > 100)
    stats["bad_ages_fixed"] = int(bad_age_mask.sum())
    df.loc[bad_age_mask, "age"] = np.nan
    df["age"] = df["age"].fillna(df.groupby("segment")["age"].transform("median"))

    # 3. Preserve MNAR missingness signal before segment-median imputation
    df["income_was_missing"] = df["income_k"].isna().astype(int)
    stats["missing_income_flagged"] = int(df["income_was_missing"].sum())
    df["income_k"] = df["income_k"].fillna(df.groupby("segment")["income_k"].transform("median"))

    stats["clean_rows"] = len(df)
    return df, stats


def main() -> None:
    raw = generate_messy_dataset(seed=42)
    clean, stats = clean_dataset(raw)

    # Assert post-cleaning invariants
    assert clean["customer_id"].nunique() == len(clean), "Duplicate customer_ids remain!"
    assert clean["age"].between(18, 100).all(), "Invalid ages remain after cleaning!"
    assert clean[["age", "income_k", "spend_usd", "converted"]].isna().sum().sum() == 0, "Unexpected NaNs remain!"
    assert stats["duplicates_removed"] == 35
    assert stats["bad_ages_fixed"] == 18

    # Verify MNAR property: customers who left income blank spend more on average
    spend_missing = float(clean.loc[clean["income_was_missing"] == 1, "spend_usd"].median())
    spend_present = float(clean.loc[clean["income_was_missing"] == 0, "spend_usd"].median())
    assert spend_missing > spend_present, "MNAR missingness signal should correlate with higher spend"

    # Verify Simpson's Paradox quantitatively!
    overall = clean.groupby("campaign")["converted"].mean()
    by_seg = clean.groupby(["segment", "campaign"])["converted"].mean().unstack()
    assert overall["B"] > overall["A"], "Overall conversion should favor B in Simpson's Paradox setup"
    assert (by_seg["A"] > by_seg["B"]).all(), "Within EVERY segment, A must beat B!"

    # Plot 4-panel EDA diagnostic figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=150)

    # Panel A: Data quality audit issues detected
    ax = axes[0, 0]
    labels = ["Duplicate\nRows", "Impossible\nAges (-5/999)", "Missing Income\n(Flagged MNAR)"]
    counts = [stats["duplicates_removed"], stats["bad_ages_fixed"], stats["missing_income_flagged"]]
    bars = ax.bar(labels, counts, color=["#e76f51", "#f4a261", "#2a9d8f"], edgecolor="black", alpha=0.88)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 6, f"{c}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_ylabel("Row Count")
    ax.set_title(f"A. Data Quality Audit (n_raw={stats['raw_rows']} -> n_clean={stats['clean_rows']})")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Skewed spend distribution (mean vs median)
    ax = axes[0, 1]
    ax.hist(clean["spend_usd"], bins=45, color="#457b9d", edgecolor="white", alpha=0.85)
    mean_sp = clean["spend_usd"].mean()
    med_sp = clean["spend_usd"].median()
    ax.axvline(med_sp, color="#2a9d8f", lw=2.3, label=f"Median = ${med_sp:.1f}")
    ax.axvline(mean_sp, color="#e63946", lw=2.3, ls="--", label=f"Mean = ${mean_sp:.1f}")
    ax.set_xlabel("Customer Spend (USD)")
    ax.set_ylabel("Count")
    ax.set_title("B. Right-Skewed Spend: Mean Pulled Up by Whales")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: MNAR signal check (missingness carries information!)
    ax = axes[1, 0]
    grp_present = np.log1p(clean.loc[clean["income_was_missing"] == 0, "spend_usd"])
    grp_missing = np.log1p(clean.loc[clean["income_was_missing"] == 1, "spend_usd"])
    bp = ax.boxplot(
        [grp_present, grp_missing],
        tick_labels=["Income Present", "Income Missing"],
        patch_artist=True,
        widths=0.45,
    )
    bp["boxes"][0].set_facecolor("#a8dadc")
    bp["boxes"][1].set_facecolor("#e9c46a")
    ax.set_ylabel("log(1 + Spend USD)")
    ax.set_title(f"C. MNAR Signal: Missing Median \\${spend_missing:.0f} vs \\${spend_present:.0f}")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Simpson's Paradox!
    ax = axes[1, 1]
    categories = ["Overall\n(Pooled)", "Standard\nSegment", "Premium\nSegment"]
    vals_a = [overall["A"] * 100, by_seg.loc["Standard", "A"] * 100, by_seg.loc["Premium", "A"] * 100]
    vals_b = [overall["B"] * 100, by_seg.loc["Standard", "B"] * 100, by_seg.loc["Premium", "B"] * 100]
    x = np.arange(len(categories))
    width = 0.34
    b1 = ax.bar(x - width / 2, vals_a, width, label="Campaign A", color="#1d3557", alpha=0.9)
    b2 = ax.bar(x + width / 2, vals_b, width, label="Campaign B", color="#e63946", alpha=0.85)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 88)
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_title("D. Simpson's Paradox: B Wins Overall, A Wins Every Segment!")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Lab 02: Systematic Cleaning Audit, MNAR Missingness & Simpson's Paradox",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(
        f"[lab02] PASS | overall(A={overall['A']:.3f}, B={overall['B']:.3f}) | "
        f"Std(A={by_seg.loc['Standard', 'A']:.3f} > B={by_seg.loc['Standard', 'B']:.3f}) | "
        f"Prem(A={by_seg.loc['Premium', 'A']:.3f} > B={by_seg.loc['Premium', 'B']:.3f}) | "
        f"saved={OUTPUT_PATH.name}"
    )


if __name__ == "__main__":
    main()
