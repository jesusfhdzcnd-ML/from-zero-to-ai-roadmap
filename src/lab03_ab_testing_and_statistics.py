"""Lab 03: Statistical Inference, A/B Testing Power & The Peeking Problem.

Demonstrates and verifies:
1. Agreement between two-proportion z-test and non-parametric permutation test
   on a conversion A/B test with a bootstrap 95% CI.
2. Statistical power curves across sample sizes and MDE targets.
3. A 1,000-trial A/A Monte Carlo simulation (zero true effect) proving that
   repeated peeking inflates false-positive rate well above alpha=0.05.

Output: outputs/lab03_ab_testing_peeking.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "lab03_ab_testing_peeking.png"


def two_prop_z_pvalue(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    p_pool = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0.0:
        return 0.0, 1.0
    z = (x2 / n2 - x1 / n1) / se
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return float(z), p_val


def power_curve_two_prop(p1: float, mde: float, n_grid: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    p2 = p1 + mde
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    se_null = np.sqrt(2.0 * ((p1 + p2) / 2.0) * (1.0 - (p1 + p2) / 2.0) / n_grid)
    se_alt = np.sqrt((p1 * (1.0 - p1) + p2 * (1.0 - p2)) / n_grid)
    z_power = (abs(p2 - p1) - z_alpha * se_null) / se_alt
    return stats.norm.cdf(z_power)


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Single realistic A/B test: baseline p=0.10, treatment p=0.125
    n_per_arm = 2500
    a = rng.binomial(1, 0.10, size=n_per_arm)
    b = rng.binomial(1, 0.125, size=n_per_arm)
    obs_diff = float(b.mean() - a.mean())
    z_stat, p_z = two_prop_z_pvalue(int(a.sum()), n_per_arm, int(b.sum()), n_per_arm)

    # Permutation test (non-parametric check)
    pooled = np.concatenate([a, b])
    n_perm = 4000
    perm_diffs = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = rng.permutation(pooled)
        perm_diffs[i] = shuffled[n_per_arm:].mean() - shuffled[:n_per_arm].mean()
    p_perm = float(np.mean(np.abs(perm_diffs) >= abs(obs_diff)))
    assert abs(p_z - p_perm) < 0.02, f"z-test ({p_z:.4f}) and permutation ({p_perm:.4f}) disagreed too much"

    # Bootstrap 95% CI for lift
    n_boot = 3000
    boot_a = rng.binomial(n_per_arm, a.mean(), size=n_boot) / n_per_arm
    boot_b = rng.binomial(n_per_arm, b.mean(), size=n_boot) / n_per_arm
    boot_diffs = boot_b - boot_a
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    # 2. Power curves
    n_grid = np.linspace(500, 12000, 200)
    pow_15 = power_curve_two_prop(0.10, 0.015, n_grid)
    pow_20 = power_curve_two_prop(0.10, 0.020, n_grid)
    pow_30 = power_curve_two_prop(0.10, 0.030, n_grid)

    # 3. Peeking A/A Simulation (H0 IS TRUE: both arms have p = 0.10!)
    n_trials = 1000
    check_points = np.arange(200, 4200, 200)  # 20 peeks!
    max_n = int(check_points[-1])
    p_null = 0.10

    sim_a = rng.binomial(1, p_null, size=(n_trials, max_n))
    sim_b = rng.binomial(1, p_null, size=(n_trials, max_n))
    cum_a = np.cumsum(sim_a, axis=1)
    cum_b = np.cumsum(sim_b, axis=1)

    p_vals_at_peeks = np.empty((n_trials, len(check_points)))
    for idx, n_chk in enumerate(check_points):
        sa = cum_a[:, n_chk - 1]
        sb = cum_b[:, n_chk - 1]
        p_pool = (sa + sb) / (2.0 * n_chk)
        se = np.sqrt(np.maximum(2.0 * p_pool * (1.0 - p_pool) / n_chk, 1e-15))
        z = (sb - sa) / n_chk / se
        p_vals_at_peeks[:, idx] = 2.0 * (1.0 - stats.norm.cdf(np.abs(z)))

    fixed_rejects = p_vals_at_peeks[:, -1] < 0.05
    fixed_fpr = float(np.mean(fixed_rejects))
    cum_peeking_fpr = np.mean(np.minimum.accumulate(p_vals_at_peeks, axis=1) < 0.05, axis=0)
    peeking_fpr = float(cum_peeking_fpr[-1])

    assert 0.025 < fixed_fpr < 0.08, f"Fixed-horizon FPR out of expected range: {fixed_fpr:.3f}"
    assert peeking_fpr > 0.15, f"Expected peeking to inflate FPR > 0.15, got {peeking_fpr:.3f}"

    # Plot 3-panel publication-style figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=150)

    # Panel A: Permutation null distribution vs observed lift
    ax = axes[0]
    ax.hist(perm_diffs * 100, bins=40, color="#a8dadc", edgecolor="white", density=True, label="Null (Permutation)")
    ax.axvline(obs_diff * 100, color="#e63946", lw=2.3, label=f"Observed = +{obs_diff*100:.2f} pp")
    ax.axvspan(ci_low * 100, ci_high * 100, color="#e63946", alpha=0.14, label=f"95% CI [{ci_low*100:.2f}, {ci_high*100:.2f}]")
    ax.set_xlabel("Lift: Treatment - Control (percentage points)")
    ax.set_ylabel("Density")
    ax.set_title(f"A. A/B Test Evidence (p_z={p_z:.4f}, p_perm={p_perm:.4f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # Panel B: Power curves
    ax = axes[1]
    ax.plot(n_grid, pow_15 * 100, lw=2.2, color="#457b9d", label="MDE = +1.5 pp")
    ax.plot(n_grid, pow_20 * 100, lw=2.2, color="#2a9d8f", label="MDE = +2.0 pp")
    ax.plot(n_grid, pow_30 * 100, lw=2.2, color="#e76f51", label="MDE = +3.0 pp")
    ax.axhline(80, color="black", ls="--", lw=1.2, label="80% target power")
    ax.set_xlabel("Sample Size per Variant (n)")
    ax.set_ylabel("Statistical Power (%)")
    ax.set_title("B. Power Curve (Baseline p = 10%, alpha = 0.05)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: Peeking FPR inflation
    ax = axes[2]
    peek_nums = np.arange(1, len(check_points) + 1)
    ax.plot(peek_nums, cum_peeking_fpr * 100, "o-", color="#d62728", lw=2.2, markersize=4.5, label="Repeated Peeking")
    ax.axhline(fixed_fpr * 100, color="#2ca02c", lw=2.2, ls="-", label=f"Single Final Test ({fixed_fpr*100:.1f}%)")
    ax.axhline(5.0, color="black", lw=1.2, ls=":", label="Nominal alpha = 5.0%")
    ax.set_xlabel("Number of Peeks (Every 200 Users/Arm)")
    ax.set_ylabel("False-Positive Rate (%)")
    ax.set_title("C. A/A Peeking Trap (1,000 Null Trials)")
    ax.set_ylim(0, max(32.0, peeking_fpr * 115))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Lab 03: A/B Testing, Power Analysis & Why Peeking Breaks p-Values",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(
        f"[lab03] PASS | obs_lift={obs_diff*100:.2f}pp | p_z={p_z:.4f} | p_perm={p_perm:.4f} | "
        f"fixed_fpr={fixed_fpr:.3f} | peeking_fpr={peeking_fpr:.3f} | saved={OUTPUT_PATH.name}"
    )


if __name__ == "__main__":
    main()
