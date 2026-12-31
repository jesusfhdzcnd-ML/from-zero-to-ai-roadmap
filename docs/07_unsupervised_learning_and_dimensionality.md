[← Module 06: Feature Engineering, Ensembles & Evaluation](06_ensembles_feature_engineering_and_evaluation.md) | [README](../README.md) | [Next: Module 08 — Bridge to Deep Learning & Modern AI →](08_bridge_to_deep_learning_and_modern_ai.md) | [Español](es/07_unsupervised_learning_and_dimensionality.md)

# Module 07: Unsupervised Learning, Dimensionality Reduction & Anomaly Detection

Not every problem comes with neat labels $y$. Often you have raw behavioral logs, sensor streams, or high-dimensional embeddings and need to **discover structure, compress features, visualize clusters, or flag rare anomalies**.

---

## 1. The Curse of Dimensionality

In high dimensions ($d = 100, 1000, \dots$), geometric intuition breaks down:

- **Exponential volume:** Keeping the same sampling density in $d$ dimensions requires exponentially more data points.
- **Distance concentration:** For random points, the ratio between the *farthest* and *nearest* neighbor distances shrinks toward `1.0`. Distance-based methods (k-NN, K-Means) become fragile unless you reduce dimensionality or have strong manifold structure.

> That is why dimensionality reduction is both a visualization tool *and* a noise-reduction step.

---

## 2. Dimensionality Reduction

### 2.1 PCA (Principal Component Analysis) — Linear & Exact

PCA finds orthogonal directions (**principal components**) that capture the **maximum variance** in centered data — computed directly via SVD (Module 02):

1. **Always standardize features first!** Otherwise a column in dollars (`0–100,000`) dominates a column in age (`18–80`).
2. Center $X$, compute $X = U \Sigma V^\top$.
3. Keep the top $k$ columns of $V$ to project $Z = X V_k \in \mathbb{R}^{n \times k}$.
4. Check the **explained variance ratio** $\sigma_j^2 / \sum_i \sigma_i^2$ on a scree plot to choose $k$ (e.g., retain 90–95% variance).

**When PCA fails:** PCA is strictly **linear**. On curved shapes (like a Swiss roll or concentric circles), PCA flattens distinct groups right on top of each other.

### 2.2 t-SNE & UMAP — Non-Linear Visualization

Both embed high-dimensional data (like images or LLM text embeddings) into 2D/3D while preserving **local neighborhoods**.

| Tool | Best For | Crucial Warning |
| :--- | :--- | :--- |
| **PCA** | Fast compression, denoising, downstream linear models | Linear only |
| **t-SNE** | Crisp 2D visual separation of local clusters | **Never trust global distances or cluster sizes!** Slow on large $n$. |
| **UMAP** | Faster than t-SNE; better preserves *some* global structure | Still non-linear; tune `n_neighbors` and `min_dist` carefully. |

> **Rule of thumb:** Never treat a pretty t-SNE/UMAP plot as proof of real clusters without validating quantitatively (silhouette, domain checks, stability across random seeds).

---

## 3. Clustering: Finding Natural Groups

| Algorithm | Shape Assumption | Needs $k$? | Handles Noise/Outliers? | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means** | Spherical, similar-sized blobs | Yes | No (pulled by outliers) | Fast baseline segmentation at scale |
| **Hierarchical (Agglomerative)** | Depends on linkage (`ward`, `complete`, `average`) | Cut dendrogram | Partial | Small/medium $n$, inspecting taxonomy |
| **DBSCAN / HDBSCAN** | Arbitrary curved/dense shapes | **No** (`eps`, `min_samples`) | **Yes** (labels noise `-1`) | Geospatial, moons, weird geometries |
| **Gaussian Mixture (GMM)** | Elliptical Gaussian clusters | Yes | Soft probabilities | Overlapping clusters needing uncertainty |

### 3.1 K-Means Essentials

1. Initialize $k$ centroids smartly using **`k-means++`** (spreads initial centers apart).
2. Alternate:
   - **Assign** each point to its nearest centroid.
   - **Update** each centroid to the mean of its assigned points.
3. Repeat until convergence. Always run multiple initializations (`n_init="auto"` in modern `scikit-learn`) and **scale features first**!

### 3.2 Evaluating Clusters (Without True Labels)

- **Inertia / Elbow Plot:** Sum of squared distances to centroids (always decreases as $k$ grows — look for an "elbow").
- **Silhouette Score** $\in [-1, 1]$: Measures cohesion vs. separation. Higher is better; `< 0` means points sit closer to the wrong cluster.
- **External metrics (when ground truth exists for benchmarking):** **Adjusted Rand Index (ARI)** and Normalized Mutual Information (NMI) — invariant to arbitrary cluster label permutations!
- **Business check (most important!):** Can a human actually describe each cluster and take a different action on it?

---

## 4. Anomaly & Novelty Detection

When anomalies are extremely rare, diverse, or unlabeled, supervised classifiers struggle. Use unsupervised detectors:

- **Isolation Forest:** Builds random axis-aligned trees. Because anomalies are few and different, they get **isolated in far fewer splits** (shorter average path length)! Fast, scalable, great default for tabular anomaly detection.
- **Local Outlier Factor (LOF):** Compares a point's local density to its $k$ neighbors' density. Spots anomalies hiding near dense clusters.
- **One-Class SVM:** Learns a tight boundary around normal data (requires careful scaling and kernel tuning).

> **Pro Tip:** Even when using unsupervised anomaly detection, curate a small labeled validation set of ~50–100 confirmed anomalies so you can measure Precision@K instead of flying blind!

---

## 5. Runnable Lab

```bash
MPLBACKEND=Agg python src/lab06_unsupervised_and_mlp_from_scratch.py
```

What [`src/lab06_unsupervised_and_mlp_from_scratch.py`](../src/lab06_unsupervised_and_mlp_from_scratch.py) demonstrates and verifies:
- **Part A (PCA & Clustering Geometry):** Plots a PCA explained-variance scree curve and compares **K-Means vs. DBSCAN** on non-linear two-moons data — asserting `DBSCAN ARI > 0.90` while K-Means cuts the moons straight across the middle!
- **Part B (Bridge to Deep Learning):** Trains a 2-layer Neural Network (MLP) **from scratch in pure NumPy backpropagation** on non-linear data (previewed in Module 08).

![PCA, K-Means vs DBSCAN & MLP from Scratch](../outputs/lab06_unsupervised_and_mlp.png)

---

## 6. Hands-On Exercises

1. **Unscaled PCA Disaster:** Create a 2-feature dataset where feature 1 is noise multiplied by `1,000` and feature 2 is clean signal in `[0, 1]`. Run PCA *without* vs. *with* `StandardScaler()` and inspect `explained_variance_ratio_`.
2. **DBSCAN Sensitivity:** In `lab06`, sweep `eps` from `0.05` to `0.50` and observe how points transition from all-noise (`-1`) → two clean moons → one giant merged cluster.
3. **Isolation Forest Precision@50:** Inject 2% extreme anomalies into a 1,000-row dataset and check how many of the top 50 lowest-scoring rows returned by `IsolationForest` are real anomalies.
4. **LLM Embeddings Exercise (Conceptual/Optional):** Given sentence embeddings of customer support tickets, explain why combining `UMAP` (2D plot) + `HDBSCAN` (clustering) lets you discover emerging complaint topics automatically.

---

## Mastery Checklist

- [ ] I understand the curse of dimensionality and why distances concentrate in high dimensions.
- [ ] I can apply PCA (with scaling!) and read a scree plot, and know why t-SNE/UMAP global distances cannot be trusted.
- [ ] I know when K-Means fails (arbitrary shapes, outliers) and when DBSCAN/GMM shines.
- [ ] I can explain how Isolation Forest detects anomalies and why a small labeled eval set still helps.

---

[← Module 06: Feature Engineering, Ensembles & Evaluation](06_ensembles_feature_engineering_and_evaluation.md) | [README](../README.md) | [Next: Module 08 — Bridge to Deep Learning & Modern AI →](08_bridge_to_deep_learning_and_modern_ai.md) | [Español](es/07_unsupervised_learning_and_dimensionality.md)
