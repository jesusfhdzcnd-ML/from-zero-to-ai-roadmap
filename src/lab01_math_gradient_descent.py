"""Lab 01: Math Foundations — Gradient Descent, Numerical Grad Check & Regularization.

Pure NumPy implementation verifying:
1. Analytical gradients for Linear (MSE) and Logistic (BCE) regression match
   central finite differences within 1e-6.
2. Gradient descent converges to the exact closed-form Normal Equations solution.
3. Effect of learning rate (too small, optimal, oscillating) on loss contours.
4. L2 (Ridge) regularization shrinks coefficient norm smoothly.

Output: outputs/lab01_gradient_descent.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "lab01_gradient_descent.png"


def numerical_gradient(fn, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute central finite-difference gradient."""
    grad = np.zeros_like(w, dtype=float)
    for j in range(len(w)):
        step = np.zeros_like(w, dtype=float)
        step[j] = eps
        grad[j] = (fn(w + step) - fn(w - step)) / (2.0 * eps)
    return grad


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def mse_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 0.0) -> float:
    n = len(y)
    residuals = X @ w - y
    return float(0.5 * np.mean(residuals ** 2) + 0.5 * (l2 / n) * np.dot(w, w))


def mse_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 0.0) -> np.ndarray:
    n = len(y)
    return (X.T @ (X @ w - y)) / n + (l2 / n) * w


def bce_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    p = np.clip(sigmoid(X @ w), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def bce_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    p = sigmoid(X @ w)
    return (X.T @ (p - y)) / len(y)


def run_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float,
    steps: int,
    w_init: np.ndarray,
    l2: float = 0.0,
) -> tuple[np.ndarray, list[float]]:
    w = w_init.copy().astype(float)
    history = [w.copy()]
    losses = [mse_loss(X, y, w, l2=l2)]
    for _ in range(steps):
        w = w - lr * mse_grad(X, y, w, l2=l2)
        history.append(w.copy())
        losses.append(mse_loss(X, y, w, l2=l2))
    return np.array(history), losses


def main() -> None:
    rng = np.random.default_rng(42)
    n = 160

    # Correlated 2D features (no intercept to visualize clean 2D contour!)
    raw = rng.normal(size=(n, 2))
    cov_factor = np.array([[1.0, 0.72], [0.0, 0.69]])
    X = raw @ cov_factor
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    true_w = np.array([2.5, -1.3])
    y = X @ true_w + rng.normal(scale=0.6, size=n)

    # 1. Verify analytical gradients against finite differences
    w_probe = np.array([0.8, -0.4])
    lin_num = numerical_gradient(lambda w: mse_loss(X, y, w, l2=1.5), w_probe)
    lin_ana = mse_grad(X, y, w_probe, l2=1.5)
    lin_diff = float(np.max(np.abs(lin_num - lin_ana)))
    assert lin_diff < 1e-6, f"Linear gradient check failed: max_diff={lin_diff}"

    y_bin = (y > np.median(y)).astype(float)
    log_num = numerical_gradient(lambda w: bce_loss(X, y_bin, w), w_probe)
    log_ana = bce_grad(X, y_bin, w_probe)
    log_diff = float(np.max(np.abs(log_num - log_ana)))
    assert log_diff < 1e-6, f"Logistic gradient check failed: max_diff={log_diff}"

    # 2. Verify GD converges to Normal Equations OLS solution
    w_ols = np.linalg.solve(X.T @ X, X.T @ y)
    w_init = np.array([-2.2, 2.4])
    hist_opt, loss_opt = run_gradient_descent(X, y, lr=0.45, steps=100, w_init=w_init)
    gd_ols_err = float(np.max(np.abs(hist_opt[-1] - w_ols)))
    assert gd_ols_err < 1e-4, f"GD did not converge to OLS: err={gd_ols_err}"

    # 3. Learning rate comparison trajectories
    hist_slow, loss_slow = run_gradient_descent(X, y, lr=0.04, steps=100, w_init=w_init)
    hist_osc, loss_osc = run_gradient_descent(X, y, lr=1.08, steps=20, w_init=w_init)
    assert loss_opt[-1] < loss_slow[-1], "Optimal LR should beat slow LR after 100 steps"

    # 4. L2 regularization path (verify norm shrinks monotonically)
    lambdas = np.logspace(-1, 3, 25)
    norms = []
    w_l2_paths = []
    for lam in lambdas:
        w_r = np.linalg.solve(X.T @ X + lam * np.eye(2), X.T @ y)
        norms.append(float(np.linalg.norm(w_r)))
        w_l2_paths.append(w_r)
    w_l2_paths = np.array(w_l2_paths)
    assert np.all(np.diff(norms) <= 1e-12), "Ridge weight norm must shrink monotonically with lambda"

    # Plot 3-panel publication-style figure
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=150)

    # Panel A: Loss contour & GD paths
    ax = axes[0]
    w1_grid = np.linspace(-3.0, 3.5, 120)
    w2_grid = np.linspace(-2.5, 3.0, 120)
    W1, W2 = np.meshgrid(w1_grid, w2_grid)
    Z = np.zeros_like(W1)
    for i in range(W1.shape[0]):
        for j in range(W1.shape[1]):
            Z[i, j] = mse_loss(X, y, np.array([W1[i, j], W2[i, j]]))
    cs = ax.contour(W1, W2, Z, levels=np.geomspace(Z.min() + 0.05, Z.max(), 18), cmap="viridis", alpha=0.75)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")
    ax.plot(hist_slow[:, 0], hist_slow[:, 1], "o-", color="#1f77b4", markersize=2.5, lw=1.6, label="Slow (lr=0.04)")
    ax.plot(hist_opt[:, 0], hist_opt[:, 1], "o-", color="#2ca02c", markersize=2.5, lw=1.8, label="Optimal (lr=0.45)")
    ax.plot(hist_osc[:, 0], hist_osc[:, 1], "o--", color="#d62728", markersize=3, lw=1.2, alpha=0.85, label="Oscillating (lr=1.08)")
    ax.scatter([w_ols[0]], [w_ols[1]], marker="*", s=180, color="gold", edgecolor="black", zorder=6, label="Closed-form OLS")
    ax.set_xlabel("$w_1$")
    ax.set_ylabel("$w_2$")
    ax.set_title("A. MSE Loss Contours & GD Paths")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.2)

    # Panel B: Loss vs Iteration
    ax = axes[1]
    ax.plot(loss_slow, color="#1f77b4", lw=2, label="Slow (lr=0.04)")
    ax.plot(loss_opt, color="#2ca02c", lw=2, label="Optimal (lr=0.45)")
    ax.plot(loss_osc, color="#d62728", lw=1.6, ls="--", label="Oscillating (lr=1.08)")
    ax.axhline(mse_loss(X, y, w_ols), color="black", ls=":", lw=1.2, label=f"OLS min = {mse_loss(X, y, w_ols):.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE Loss (log scale)")
    ax.set_title("B. Convergence Speed by Learning Rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: L2 Regularization shrinkage path
    ax = axes[2]
    ax.plot(lambdas, w_l2_paths[:, 0], lw=2.2, color="#9467bd", label="$w_1$ (Ridge)")
    ax.plot(lambdas, w_l2_paths[:, 1], lw=2.2, color="#ff7f0e", label="$w_2$ (Ridge)")
    ax.plot(lambdas, norms, lw=1.8, ls="--", color="#222222", label=r"$\|w\|_2$ norm")
    ax.set_xscale("log")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlabel(r"L2 Penalty $\lambda$ (log scale)")
    ax.set_ylabel("Coefficient Value")
    ax.set_title("C. Ridge (L2) Shrinkage Path")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Lab 01: Gradient Descent, Finite-Difference Check & L2 Regularization",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(
        f"[lab01] PASS | lin_grad_diff={lin_diff:.2e} | log_grad_diff={log_diff:.2e} "
        f"| gd_vs_ols_err={gd_ols_err:.2e} | saved={OUTPUT_PATH.name}"
    )


if __name__ == "__main__":
    main()
