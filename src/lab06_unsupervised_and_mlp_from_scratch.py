"""Lab 06: Unsupervised Learning (PCA, K-Means vs DBSCAN) & MLP Backprop from Scratch.

Part A — Unsupervised Structure:
  - PCA explained variance scree plot on correlated 10D data.
  - K-Means vs. DBSCAN on non-linear two-moons geometry (verifies DBSCAN ARI > 0.90).

Part B — Bridge to Deep Learning:
  - A 2-layer Neural Network (tanh hidden layer + sigmoid output) built and trained
    ENTIRELY FROM SCRATCH in pure NumPy backpropagation on non-linear concentric
    circles data (verifies test accuracy > 0.92, far above linear Logistic Regression).

Output: outputs/lab06_unsupervised_and_mlp.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "lab06_unsupervised_and_mlp.png"


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


class TinyMLP:
    """Two-layer binary classifier trained via manual NumPy backpropagation."""

    def __init__(self, in_dim: int, hidden_dim: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        # Xavier initialization for tanh / sigmoid layers
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, 1))
        self.b2 = np.zeros((1, 1))

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z1 = X @ self.W1 + self.b1
        A1 = np.tanh(Z1)
        Z2 = A1 @ self.W2 + self.b2
        A2 = sigmoid(Z2)
        return A1, A2

    def fit(self, X: np.ndarray, y: np.ndarray, lr: float = 0.8, epochs: int = 1200) -> list[float]:
        n = len(X)
        y_col = y.reshape(-1, 1).astype(float)
        losses: list[float] = []

        for _ in range(epochs):
            # Forward pass
            A1, A2 = self.forward(X)
            A2_clip = np.clip(A2, 1e-12, 1.0 - 1e-12)
            loss = float(-np.mean(y_col * np.log(A2_clip) + (1.0 - y_col) * np.log(1.0 - A2_clip)))
            losses.append(loss)

            # Backward pass (chain rule!)
            dZ2 = (A2 - y_col) / n
            dW2 = A1.T @ dZ2
            db2 = np.sum(dZ2, axis=0, keepdims=True)

            dA1 = dZ2 @ self.W2.T
            dZ1 = dA1 * (1.0 - A1 ** 2)  # derivative of tanh
            dW1 = X.T @ dZ1
            db1 = np.sum(dZ1, axis=0, keepdims=True)

            # Gradient descent update
            self.W1 -= lr * dW1
            self.b1 -= lr * db1
            self.W2 -= lr * dW2
            self.b2 -= lr * db2

        return losses

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        _, A2 = self.forward(X)
        return A2.ravel()


def main() -> None:
    rng = np.random.default_rng(42)

    # ---- PART A1: PCA Explained Variance on 10D data with 3 latent factors ----
    latent = rng.normal(size=(400, 3))
    proj = rng.normal(size=(3, 10))
    X_10d = latent @ proj + rng.normal(scale=0.35, size=(400, 10))
    X_10d_s = StandardScaler().fit_transform(X_10d)
    pca = PCA().fit(X_10d_s)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    assert cum_var[2] > 0.85, f"Top 3 PCs should capture >85% variance, got {cum_var[2]:.3f}"

    # ---- PART A2: K-Means vs DBSCAN on Two Moons ----
    X_moons, y_moons = make_moons(n_samples=450, noise=0.06, random_state=42)
    X_moons_s = StandardScaler().fit_transform(X_moons)
    km_labels = KMeans(n_clusters=2, n_init="auto", random_state=42).fit_predict(X_moons_s)
    db_labels = DBSCAN(eps=0.32, min_samples=6).fit_predict(X_moons_s)

    km_ari = float(adjusted_rand_score(y_moons, km_labels))
    db_ari = float(adjusted_rand_score(y_moons, db_labels))
    assert db_ari > 0.90, f"DBSCAN ARI should exceed 0.90 on two moons, got {db_ari:.3f}"
    assert db_ari > km_ari + 0.25, f"DBSCAN ({db_ari:.3f}) should crush K-Means ({km_ari:.3f}) on moons"

    # ---- PART B: 2-Layer MLP from Scratch on Concentric Circles ----
    X_circ, y_circ = make_circles(n_samples=600, noise=0.08, factor=0.45, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X_circ, y_circ, test_size=0.3, stratify=y_circ, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    lin_clf = LogisticRegression().fit(X_tr_s, y_tr)
    lin_acc = float(lin_clf.score(X_te_s, y_te))

    mlp = TinyMLP(in_dim=2, hidden_dim=16, seed=42)
    losses = mlp.fit(X_tr_s, y_tr, lr=0.9, epochs=1200)
    mlp_tr_acc = float(np.mean((mlp.predict_proba(X_tr_s) >= 0.5) == y_tr))
    mlp_te_acc = float(np.mean((mlp.predict_proba(X_te_s) >= 0.5) == y_te))
    assert mlp_tr_acc > 0.92 and mlp_te_acc > 0.92, (
        f"MLP accuracy too low: train={mlp_tr_acc:.3f}, test={mlp_te_acc:.3f}"
    )

    # Plot 2x2 publication-style figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=150)

    # Panel A: PCA Scree & Cumulative Variance
    ax = axes[0, 0]
    pcs = np.arange(1, len(pca.explained_variance_ratio_) + 1)
    ax.bar(pcs, pca.explained_variance_ratio_ * 100, color="#457b9d", alpha=0.82, label="Individual PC")
    ax.plot(pcs, cum_var * 100, "o-", color="#e63946", lw=2.0, label="Cumulative")
    ax.axhline(90, color="gray", ls="--", lw=1.1, label="90% threshold")
    ax.set_xticks(pcs)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance Explained (%)")
    ax.set_title(f"A. PCA Scree Plot (Top 3 PCs = {cum_var[2]*100:.1f}%)")
    ax.legend(fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: K-Means vs DBSCAN side by side (plot DBSCAN colored, K-Means boundary line concept via marker)
    ax = axes[0, 1]
    km_centers = KMeans(n_clusters=2, n_init="auto", random_state=42).fit(X_moons_s).cluster_centers_
    ax.scatter(X_moons_s[:, 0], X_moons_s[:, 1], c=db_labels, cmap="Set1", s=20, alpha=0.85, edgecolor="none")
    ax.scatter(km_centers[:, 0], km_centers[:, 1], marker="X", s=160, color="gold", edgecolor="black", zorder=6, label="K-Means centroids")
    # K-Means decision line (perpendicular bisector of the 2 centroids)
    mid = km_centers.mean(axis=0)
    diff = km_centers[1] - km_centers[0]
    perp = np.array([-diff[1], diff[0]])
    t_line = np.linspace(-2.5, 2.5, 50)
    line = mid + np.outer(t_line, perp)
    ax.plot(line[:, 0], line[:, 1], "k--", lw=1.8, label=f"K-Means cut (ARI={km_ari:.2f})")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel("Scaled $x_1$")
    ax.set_ylabel("Scaled $x_2$")
    ax.set_title(f"B. Two Moons: DBSCAN (ARI={db_ari:.2f}) vs. K-Means (ARI={km_ari:.2f})")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(alpha=0.2)

    # Panel C: Pure-NumPy MLP non-linear decision boundary
    ax = axes[1, 0]
    xx, yy = np.meshgrid(np.linspace(-2.4, 2.4, 180), np.linspace(-2.4, 2.4, 180))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = mlp.predict_proba(grid).reshape(xx.shape)
    cf = ax.contourf(xx, yy, zz, levels=25, cmap="RdBu_r", alpha=0.72)
    fig.colorbar(cf, ax=ax, label="P(class = 1)")
    ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.8)
    ax.scatter(X_te_s[:, 0], X_te_s[:, 1], c=y_te, cmap="RdBu_r", edgecolor="black", s=24, lw=0.6)
    ax.set_xlabel("Scaled $x_1$")
    ax.set_ylabel("Scaled $x_2$")
    ax.set_title(f"C. Pure-NumPy MLP Boundary (Test={mlp_te_acc*100:.1f}% vs Lin={lin_acc*100:.1f}%)")

    # Panel D: MLP training loss curve
    ax = axes[1, 1]
    ax.plot(losses, color="#1d3557", lw=2.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.set_title(f"D. MLP Backprop Training Loss (Final = {losses[-1]:.4f})")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Lab 06: Unsupervised Structure & Pure-NumPy Neural Network Backpropagation",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(
        f"[lab06] PASS | pca_top3={cum_var[2]:.3f} | moons(DBSCAN_ARI={db_ari:.3f}, KM_ARI={km_ari:.3f}) | "
        f"circles(MLP_test={mlp_te_acc:.3f}, Lin_test={lin_acc:.3f}) | saved={OUTPUT_PATH.name}"
    )


if __name__ == "__main__":
    main()
