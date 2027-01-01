[← Module 09: MLOps, Capstones & Career](09_mlops_projects_and_career_roadmap.md) | [README](../README.md) | [Next: Guide — Cloud VMs & Google Colab →](11_cloud_vms_and_google_colab.md) | [Español](es/10_case_study_cellpose_cell_modeling.md)

# Applied Case Study: Modeling Single Cells from Cellpose Outputs

![Editorial illustration: microscopy cell silhouettes transitioning into geometric ellipses, spatial graph, and scatter clusters](../assets/illustration_cellpose_pipeline.png)

> **Why this case study is here:** Many learners come to AI from biology, microscopy, physics, or biomedical engineering. **Cellpose** gives you gorgeous cell segmentation masks — *and then what?* Turning those masks into trustworthy scientific conclusions is a textbook demonstration of why **Data Analysis, QC, Statistics, and Classical ML** matter more than chasing bigger neural networks.

---

## 1. End-to-End Architecture: From Microscopy Pixels to Biological Insight

Cellpose solves **instance segmentation** (finding *where* each individual cell is). **Cell modeling** starts immediately after: extracting quantitative descriptors, removing artifacts, normalizing batch effects, preventing slide-level leakage, and modeling phenotypes, tissue neighborhoods, or live-cell dynamics.

```mermaid
flowchart LR
    A["Raw Microscopy<br/>TIFF / Zarr<br/>(Cyto + Nuclei + Marker)"] --> B["Cellpose<br/>Instance Segmentation<br/>(Pretrained DL)"]
    B --> C["Integer Label Masks<br/>0 = background<br/>1..N = cell IDs"]
    C --> D["Feature Extraction<br/>(Morphology + Intensity<br/>+ Texture + Spatial)"]
    D --> E["Single-Cell QC &<br/>Batch Normalization<br/>(Border, Debris, MAD)"]
    E --> F["Group-Aware ML & Stats<br/>(StratifiedGroupKFold,<br/>GBDT, PCA/UMAP, Spatial)"]
    E -.-> G["Optional Hybrid:<br/>DINOv2 / ViT Cell-Crop<br/>Embeddings + Fusion"]
```

Notice how **every single concept** from Modules 02–08 shows up here in real life:
- **Linear algebra / eigenvalues** (Module 02) → cell major/minor axes, eccentricity, PCA.
- **Data quality audit** (Module 03) → border truncation, debris specks, merged doublets, illumination drift.
- **Statistics & pseudoreplication** (Module 04) → slides/donors are the true independent units, *not* individual cells!
- **Group splitting & leakage** (Module 05) → `StratifiedGroupKFold(groups=slide_id)` prevents memorizing microscope lighting.
- **Pipelines, PR-AUC & calibration** (Module 06) → imbalanced rare phenotypes (e.g., mitotic or apoptotic cells).
- **Unsupervised profiling & anomaly detection** (Module 07) → discovering morphological subpopulations & flagging bad masks.
- **Hybrid deep learning** (Module 08) → when to combine tabular `regionprops` with pretrained vision embeddings on cell crops.

---

## 2. Understanding Cellpose Outputs

When you run Cellpose on a 2D image of shape `(H, W)` (or multi-channel `(C, H, W)`), it returns four objects:

```python
masks, flows, styles, diams = model.eval(img, diameter=None, channels=[2, 1])
```

| Output | Shape / Dtype | Meaning & Modeling Role |
| :--- | :--- | :--- |
| `masks` | `(H, W)` `uint16`/`int32` | **Your primary input.** `0` = background; every positive integer `1..N` marks the pixels of one distinct cell. *(Watch out for `uint16` overflow if an image has >65,535 cells.)* |
| `flows` | List of arrays | `[HSV_vis, dP_flows, cellprob, final_p]`. `cellprob` is the per-pixel probability of being inside a cell — great for **mask confidence QC**! |
| `styles` | `(256,)` float vector | Global image-level style embedding used internally by Cellpose to adapt to imaging modality (not per-cell!). |
| `*_seg.npy` | Dict saved by GUI/CLI | NumPy archive containing `img`, `masks`, `outlines`, `flows`, `chan_choose`, `diameter`, and optional user corrections. |

> **Golden Tip:** Cellpose's `masks` array is a **lookup map**, not a binary image. Never threshold it as `masks > 0` before extracting single-cell features, or you will fuse neighboring cells into one blob!

---

## 3. Stage 1: Converting Masks Into a Single-Cell Tabular Dataset

The standard scientific workflow pairs `cellpose` with `skimage.measure.regionprops_table` (and `scipy.spatial.cKDTree` for spatial context).

### 3.1 Production Python Recipe (`cellpose` + `scikit-image`)

> **Note:** `cellpose` and `scikit-image` are **not** required in this repository's lightweight `requirements.txt`. Use this snippet in your dedicated bioimaging environment (`pip install cellpose scikit-image`), and run the pure NumPy/SciPy offline equivalent in [`src/lab07_cellpose_single_cell_modeling.py`](../src/lab07_cellpose_single_cell_modeling.py).

```python
import numpy as np
import pandas as pd
from cellpose import models
from scipy.spatial import cKDTree
from skimage.measure import regionprops_table


def extract_cells_from_fov(
    img_chyx: np.ndarray,
    slide_id: str,
    fov_id: str,
    pixel_size_um: float = 0.65,
    diameter: float | None = 30.0,
) -> pd.DataFrame:
    """Segment one multi-channel FOV with Cellpose and return a single-cell table."""
    model = models.CellposeModel(gpu=True)  # In Cellpose 4.x: CellposeModel; set gpu=False on CPU
    masks, flows, _ = model.eval(
        img_chyx,
        diameter=diameter,
        channels=[1, 0],  # e.g., cytoplasm=ch1, nuclei=ch0 (adjust for your Cellpose version/assay)
    )

    # Convert (C, H, W) -> (H, W, C) for skimage intensity features
    intensity_hwc = np.moveaxis(img_chyx, 0, -1)

    props = regionprops_table(
        label_image=masks,
        intensity_image=intensity_hwc,
        properties=(
            "label",
            "centroid",
            "bbox",
            "area",
            "perimeter",
            "eccentricity",
            "solidity",
            "extent",
            "major_axis_length",
            "minor_axis_length",
            "intensity_mean",
            "intensity_max",
            "intensity_min",
        ),
    )
    df = pd.DataFrame(props)
    if df.empty:
        return df

    # Derived physical & shape descriptors
    h, w = masks.shape
    df["slide_id"] = slide_id
    df["fov_id"] = fov_id
    df["area_um2"] = df["area"] * (pixel_size_um ** 2)
    df["circularity"] = (4.0 * np.pi * df["area"]) / np.maximum(df["perimeter"] ** 2, 1e-6)
    df["aspect_ratio"] = df["major_axis_length"] / np.maximum(df["minor_axis_length"], 1e-6)
    df["touches_border"] = (
        (df["bbox-0"] == 0)
        | (df["bbox-1"] == 0)
        | (df["bbox-2"] == h)
        | (df["bbox-3"] == w)
    )

    # Spatial neighborhood features (nearest-neighbor distance & local crowding)
    coords = df[["centroid-0", "centroid-1"]].to_numpy() * pixel_size_um
    tree = cKDTree(coords)
    if len(coords) >= 2:
        dists, _ = tree.query(coords, k=2)
        df["nn_dist_um"] = dists[:, 1]
    else:
        df["nn_dist_um"] = np.nan
    df["local_density_50um"] = np.array([len(idx) - 1 for idx in tree.query_ball_point(coords, r=50.0)])

    return df
```

### 3.2 Feature Taxonomy for Single-Cell Modeling

| Category | Example Features | Biological Meaning |
| :--- | :--- | :--- |
| **Morphology** | `area`, `perimeter`, `circularity` ($4\pi A / P^2$), `eccentricity`, `aspect_ratio`, `solidity`, `extent`, Feret diameter | Growth, spreading, elongation, blebbing, ruffling, mitotic rounding |
| **Fluorescence Intensity** | `mean`, `std`, `p90`, `integrated = mean × area`, **background-subtracted** signal, **nuclear-to-cytoplasmic (N/C) ratio** | Protein expression, activation markers, transcription factor translocation (e.g., YAP/NF-κB) |
| **Texture** | GLCM contrast/homogeneity/entropy, radial intensity profile, Haralick features | Chromatin condensation, granularity, vesicle clustering |
| **Spatial Context** | `nn_dist_um`, local cell density within radius $R$, neighbor phenotype fraction | Contact inhibition, immune infiltration, niche signaling |
| **Segmentation QC** | `touches_border`, mean `cellprob` inside mask, bbox aspect ratio | Mask reliability (filter artifacts *before* modeling!) |

> **Always convert pixels to physical units ($\mu\text{m}$, $\mu\text{m}^2$)** if your dataset mixes objectives or magnifications! A cell photographed at 40× looks 4× larger in pixel area than the exact same cell at 20×.

### 3.3 Beyond Scalar Shape Metrics: Contour Reconstruction & LOCO-EFA

Scalar descriptors such as `area`, `eccentricity`, and `circularity` are fast and interpretable, but two very different cell shapes — say, a smooth oval and a cell forming three protrusions — can share identical area and circularity. When subtle boundary geometry matters, extract the **closed cell contour** from each Cellpose mask (for example with OpenCV's `cv2.findContours`) and describe it in frequency space:

1. **Elliptic Fourier Analysis (EFA):** Parameterize the closed contour $(x(t), y(t))$ by arc length $t \in [0, T)$ and expand both coordinates as a truncated Fourier series of harmonics $k = 1, \dots, K$:
   $$x(t) = a_0 + \sum_{k=1}^K \left(a_k \cos\frac{2\pi k t}{T} + b_k \sin\frac{2\pi k t}{T}\right), \qquad y(t) = c_0 + \sum_{k=1}^K \left(c_k \cos\frac{2\pi k t}{T} + d_k \sin\frac{2\pi k t}{T}\right)$$
   Each harmonic contributes a rotating ellipse; low harmonics capture coarse shape, while higher harmonics reconstruct fine protrusions and ruffling.
2. **LOCO-EFA (*Lobe Contribution Elliptic Fourier Analysis*, Sánchez-Corrales et al., *Development* 2018):** Standard EFA coefficients depend on cell rotation and contour starting point, and normalization ambiguities distort lobe interpretation. LOCO-EFA converts each elliptic harmonic into **translation-, rotation-, and starting-point-invariant lobe contributions $L_n$**:
   - $L_1$ reflects the overall ellipse scale.
   - $L_2$ measures elongation / bilateral (two-lobe) symmetry.
   - $L_3, L_4, \dots$ quantify three-lobed, four-lobed, and higher-order boundary complexity (blebs, pseudopods, epithelial jigsaw lobes).
3. **Why this plugs straight into Classical ML:** Appending $L_1, \dots, L_K$ to your `regionprops` table produces a fixed-length, interpretable, geometry-invariant feature vector ready for **PCA, UMAP, clustering, or GBDT classification** — often capturing morphological shifts that simple scalar metrics miss completely.

> **Adding your own anonymized microscopy figure:** This repository includes a lightweight helper script, [`scripts/render_real_cellpose_example.py`](../scripts/render_real_cellpose_example.py), that takes either a Cellpose `*_seg.npy` archive or an `--image` + `--mask` pair, runs border/debris QC, computes `regionprops`-style metrics plus normalized radial Fourier contour harmonics, renders a 3-panel figure, and prints a ready-to-paste Markdown summary table.

---

## 4. Stage 2: Single-Cell Quality Control (QC) & Batch Normalization

Raw Cellpose tables always contain segmentation artifacts and technical drift. Run this checklist before fitting any model:

### 4.1 Automated Mask QC Filters

1. **Remove border-touching cells (`touches_border == True`):** Cells sliced by the edge of the field of view have artificially low area, distorted circularity, and biased aspect ratios.
2. **Filter debris (`area < min_area_um2`):** Tiny bright specks or dust particles segmented as cells.
3. **Flag merged doublets (`area > max_area_um2` or unusually low `solidity`):** Two touching cells accidentally fused into a single dumbbell mask (low solidity = area / convex hull area).
4. **Check per-FOV cell counts:** An image with `3` cells when every neighbor has `180` usually means out-of-focus blur or a wrong `diameter` setting.
5. **Inspect Cellpose's `cellprob` map (if saved):** Masks with low average interior probability are often noisy false positives.

### 4.2 Illumination & Staining Batch Effects

In real microscopy, **Slide 2 is almost never identical to Slide 1**. Laser power drifts, antibody staining efficiency varies, incubation temperature shifts, and background autofluorescence changes from day to day.

**Robust per-slide (or per-plate negative-control) normalization:**

$$x_{\text{norm}} = \frac{x - \operatorname{median}_{\text{slide}}(x)}{1.4826 \cdot \operatorname{MAD}_{\text{slide}}(x)}$$

- Why **median & MAD** instead of mean & std? Because a few saturated dead cells or dust specks blow up the mean and standard deviation! The constant `1.4826` puts MAD on the same scale as a Gaussian standard deviation.
- **Even better (when experimental design allows):** Normalize against **negative-control wells (e.g., DMSO)** on the *same plate*, not all cells pooled! *(Warning: if Slide A has 90% Activated cells and Slide B has 10% Activated cells, naive per-slide median centering will shift the biology too — always inspect control distributions first!)*

---

## 5. Stage 3: The #1 Bioimaging Pitfall — Slide Leakage & Pseudoreplication

### 5.1 Why Random `train_test_split` Lies to You

Suppose you collect 4,000 cells across 8 slides and call `train_test_split(X, y)` at the **cell level**:
- Cells from **Slide 3** appear in *both* train and test.
- Your model learns: *"Brightness around `142` means Slide 3, and Slide 3 happens to be mostly Activated!"*
- Your random CV score looks glorious (`0.96 AUC`) — then the model collapses when tested on **Slide 9** from next week's experiment!

**The non-negotiable fix:** Split and cross-validate by **biological/technical group** (`slide_id`, `patient_id`, `well_id`, or `donor_id`):

```python
from sklearn.model_selection import StratifiedGroupKFold

cv = StratifiedGroupKFold(n_splits=4)
for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups=df["slide_id"])):
    # Every cell from a slide stays strictly inside EITHER train OR validation!
    ...
```

> You will prove this exact failure mode quantitatively in [`src/lab07_cellpose_single_cell_modeling.py`](../src/lab07_cellpose_single_cell_modeling.py), comparing **Leaky Random CV** vs. **Honest Raw Group CV** vs. **Honest Normalized Group CV**.

### 5.2 Statistical Pseudoreplication (Module 04 Connection)

If you treat 5,000 cells from 3 treated mice and 5,000 cells from 3 control mice as $n = 10{,}000$ independent samples in a t-test, **your p-value will be astronomically tiny and completely invalid**!

- Your true biological sample size is **$n = 3$ vs. $3$**, not $5{,}000$ vs. $5{,}000$.
- **Correct approach:** Aggregate to **per-replicate summaries** (median/mean per slide/animal) before running hypothesis tests or permutation tests, OR fit a **hierarchical / linear mixed-effects model** with random intercepts per slide/donor.

---

## 6. Stage 4: Four Modeling Paradigms on Cellpose Features

Once your table is clean, normalized, and grouped honestly, four complementary modeling paths open up:

| Paradigm | Goal | Recommended Starting Model | Key Metric / Diagnostic |
| :--- | :--- | :--- | :--- |
| **1. Supervised Phenotyping** | Classify cell states (resting vs. activated, healthy vs. diseased, mitotic, apoptotic) | `Pipeline` + `LogisticRegression` → `HistGradientBoostingClassifier` | **PR-AUC** (for rare states), ROC-AUC, Brier calibration, **Permutation Importance** on held-out slides |
| **2. Unsupervised Morphological Profiling** | Discover unexpected subpopulations or drug mechanism-of-action clusters | `StandardScaler` → `PCA` → `UMAP` (viz only) + `DBSCAN` / `HDBSCAN` / `GMM` / `Leiden` | Silhouette, cluster stability across seeds, **Isolation Forest** for rare/artifact cells |
| **3. Spatial Tissue Modeling** | Ask how a cell's state depends on its microenvironment | `cKDTree` / Delaunay graph features + GBDT → *later* Graph Neural Networks (GNNs) | Compare model with vs. without neighbor features (ablation!), spatial autocorrelation (Moran's $I$) |
| **4. Live-Cell Temporal Tracking** | Model migration speed, division rate, cell-cycle duration, fate transitions | Link Cellpose masks frame-to-frame (Hungarian / `btrack` / TrackMate) → trajectory features / HMMs | Track length, switch/merge error rate, mean squared displacement (MSD) |

---

## 7. Stage 5: Tabular Features vs. Deep Cell-Crop Embeddings

When should you stick to `regionprops` tabular features versus cropping each cell into a PNG patch and feeding it to a vision model?

| Criterion | `regionprops` + GBDT (Classical) | Pretrained Vision Embeddings (e.g., DINOv2 / ViT) | Hybrid Fusion (Both!) |
| :--- | :--- | :--- | :--- |
| **Interpretability** | **Very high** (exact µm², circularity, marker ratio) | Low (abstract latent dimensions) | High on tabular + extra lift from texture |
| **Small datasets (<2k cells)** | **Strongest & safest** | Risk of overfitting head if not regularized | Good with Ridge/Logistic probe |
| **Subtle internal patterns** (actin fibers, organelle layout) | Often misses fine geometry | **Shines!** | **Best overall ceiling** |
| **Compute & speed** | CPU, seconds | GPU recommended for large plates | Moderate |
| **Batch robustness** | High (with explicit control norm) | Still vulnerable to microscope artifacts! | Verify strictly with `StratifiedGroupKFold`! |

**Best-practice strategy (same as Module 08):** Always build the clean `regionprops` + GBDT baseline first. Add deep crop embeddings *only* if you can prove an honest gain on **held-out slides/donors**.

---

## 8. Runnable Lab 07 (Offline, Pure NumPy/SciPy/scikit-learn)

Run the companion lab to watch the entire Cellpose-to-modeling pipeline run end-to-end with zero heavy bioimaging dependencies:

```bash
# macOS / Linux
MPLBACKEND=Agg python src/lab07_cellpose_single_cell_modeling.py

# Windows (PowerShell)
$env:MPLBACKEND="Agg"; python src/lab07_cellpose_single_cell_modeling.py
```

What [`src/lab07_cellpose_single_cell_modeling.py`](../src/lab07_cellpose_single_cell_modeling.py) builds and asserts:
- Simulates **8 microscope slides (FOVs)** with Cellpose-style integer label masks, two fluorescence channels (`ch1`, `ch2`), realistic **border-cut & debris artifacts**, and **slide-level illumination batch drift** confounded with phenotype prevalence.
- Extracts morphology (`area`, `circularity`, `eccentricity`, `aspect_ratio`, `extent`), fluorescence (`ch1_mean`, `ch2_mean`, `ch2_p90`, `ch2_ch1_ratio`), and spatial (`nn_dist` via `cKDTree`) features into a Pandas table.
- Applies automated QC filtering (asserting `0` border cells and `0` debris remain).
- Proves quantitatively via assertions that:
  1. **Leaky Random CV** hides illumination shift and reports inflated cross-cell performance.
  2. **Honest `StratifiedGroupKFold` (raw features)** exposes severe drop on unseen slides.
  3. **Per-slide robust normalization** restores strong, honest cross-slide generalization (`ROC-AUC > 0.90`, `PR-AUC > 0.85`).
- Plots a 4-panel diagnostic figure including mask contours (retained vs. QC-rejected), 2D PCA morphology/intensity map, CV comparison, and held-out permutation importances.

![Cellpose Single-Cell Modeling, QC & Slide-Leakage Audit](../outputs/lab07_cellpose_cell_modeling.png)

---

## 9. Hands-On Exercises

1. **Doublet Detector:** Add a synthetic merged-doublet cell (two overlapping ellipses sharing one mask ID) into `lab07` and implement a `solidity` filter (`area / convex_hull_area`) to reject it automatically.
2. **Spatial Ablation:** Drop `nn_dist` and compare cross-slide CV; then simulate a biological rule where cells touching neighbors are more likely to be Activated and measure how much spatial context boosts PR-AUC.
3. **Pseudoreplication Check:** On the table produced by `lab07`, compute the naive cell-level Welch's t-test p-value on `ch2_mean` vs. the **honest slide-level** t-test (`n = 8` slides). Notice how wildly different the uncertainty looks!
4. **Unsupervised Recovery:** Run `KMeans(n_clusters=2)` and `GMM(n_components=2)` on the standardized, normalized features without looking at labels `y`, and evaluate how well unsupervised clustering recovers Resting vs. Activated using Adjusted Rand Index (ARI).
5. **Real Microscopy Pipeline:** Download a sample dataset from the [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/) or the Cellpose demo images, run `CellposeModel`, save masks, and reuse the exact QC + `StratifiedGroupKFold` template above.

---

## Mastery Checklist

- [ ] I know what Cellpose returns (`masks`, `flows`, `styles`, `_seg.npy`) and why `masks` must stay integer-labeled (never binarized prematurely).
- [ ] I can convert masks into a physical-unit single-cell feature table with morphology, intensity, and `cKDTree` spatial descriptors.
- [ ] I always filter border-touching cells, debris, and merged doublets before modeling.
- [ ] I understand why random cell-level splits leak slide/batch lighting and always validate with `StratifiedGroupKFold(groups=slide_id)`.
- [ ] I avoid pseudoreplication by aggregating to biological replicates (or using mixed-effects models) for p-values.
- [ ] I know when `regionprops` + GBDTs beat deep cell-crop embeddings — and how to test hybrid fusion honestly.

---

[← Module 09: MLOps, Capstones & Career](09_mlops_projects_and_career_roadmap.md) | [README](../README.md) | [Next: Guide — Cloud VMs & Google Colab →](11_cloud_vms_and_google_colab.md) | [Español](es/10_case_study_cellpose_cell_modeling.md)
