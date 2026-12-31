"""Lab 07: Modeling Single Cells from Cellpose-Style Segmentation Outputs.

Offline, pure NumPy/SciPy/scikit-learn walkthrough of the full post-Cellpose pipeline:
  1. Simulates 8 microscope slides (FOVs) with integer label masks (0=background, 1..N=cells),
     dual-channel fluorescence (ch1=structural, ch2=activation marker), realistic artifacts
     (border-truncated cells & tiny debris specks), and slide-level illumination drift
     partially confounded with phenotype prevalence.
  2. Extracts morphology, fluorescence intensity, ratio, and cKDTree nearest-neighbor
     features into a Pandas single-cell DataFrame.
  3. Runs automated QC filtering (border removal + minimum area debris filter).
  4. Quantitatively proves slide-level data leakage & batch normalization:
       - Leaky random StratifiedKFold hides illumination shift.
       - Honest StratifiedGroupKFold (raw intensity) drops sharply on unseen slides.
       - Per-slide robust normalization ((x - median) / (1.4826 * MAD)) restores
         strong, honest cross-slide generalization.
  5. Plots a 4-panel publication-style diagnostic figure.

Output: outputs/lab07_cellpose_cell_modeling.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, find_objects
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "lab07_cellpose_cell_modeling.png"


def _paint_ellipse(
    mask: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    cell_id: int,
    cy: float,
    cx: float,
    ry: float,
    rx: float,
    theta: float,
    i1_base: float,
    i2_base: float,
    rng: np.random.Generator,
) -> int:
    """Paint one rotated elliptical cell into label mask and dual fluorescence channels."""
    h, w = mask.shape
    pad = int(np.ceil(max(rx, ry))) + 2
    y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)
    x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]

    dy = yy - cy
    dx = xx - cx
    ct, st = np.cos(theta), np.sin(theta)
    u = dx * ct + dy * st
    v = -dx * st + dy * ct
    region = (u / rx) ** 2 + (v / ry) ** 2 <= 1.0

    # Keep non-overlapping cells only
    sub_mask = mask[y0:y1, x0:x1]
    write = region & (sub_mask == 0)
    px_count = int(write.sum())
    if px_count == 0:
        return 0

    sub_mask[write] = cell_id
    # Mild radial falloff like real cytoplasmic fluorescence + shot noise
    radial = np.clip(1.0 - 0.35 * ((u / rx) ** 2 + (v / ry) ** 2), 0.3, 1.0)
    ch1[y0:y1, x0:x1][write] += i1_base * radial[write] + rng.normal(0.0, 5.0, px_count)
    ch2[y0:y1, x0:x1][write] += i2_base * radial[write] + rng.normal(0.0, 6.0, px_count)
    return px_count


def simulate_cellpose_slides(seed: int = 42) -> list[dict]:
    """Generate 8 synthetic microscope FOVs with Cellpose-style masks and batch drift."""
    rng = np.random.default_rng(seed)
    h, w = 260, 260

    # Large, non-monotonic slide-level illumination & staining offsets
    # (independent of phenotype prevalence — simulates real multi-plate/exposure drift!)
    slide_configs = [
        # (slide_id, activated_prob, ch1_offset, ch2_offset)
        ("slide_01", 0.42, -55.0, -68.0),
        ("slide_02", 0.48,  60.0,  72.0),
        ("slide_03", 0.40, -35.0,  55.0),
        ("slide_04", 0.52,  45.0, -58.0),
        ("slide_05", 0.46, -60.0,  30.0),
        ("slide_06", 0.54,  30.0, -35.0),
        ("slide_07", 0.44, -20.0,  65.0),
        ("slide_08", 0.50,  55.0, -25.0),
    ]

    slides: list[dict] = []
    for slide_id, p_act, off1, off2 in slide_configs:
        mask = np.zeros((h, w), dtype=np.int32)
        ch1 = np.full((h, w), 120.0 + off1, dtype=float) + rng.normal(0.0, 4.0, (h, w))
        ch2 = np.full((h, w), 120.0 + off2, dtype=float) + rng.normal(0.0, 4.5, (h, w))

        labels_map: dict[int, int] = {}
        cell_id = 1
        target_interior = 42
        placed = 0
        attempts = 0
        while placed < target_interior and attempts < 800:
            attempts += 1
            cy = float(rng.uniform(22, h - 22))
            cx = float(rng.uniform(22, w - 22))
            is_act = int(rng.random() < p_act)
            if is_act == 0:
                # Resting: smaller, rounder, lower ch2 (realistic overlap!)
                r_base = rng.normal(9.6, 1.5)
                rx = float(np.clip(r_base * rng.normal(1.08, 0.10), 6.2, 14.0))
                ry = float(np.clip(r_base / rng.normal(1.08, 0.10), 5.8, 13.0))
                i1 = float(rng.normal(90.0, 15.0))
                i2 = float(rng.normal(65.0, 16.0))
            else:
                # Activated: slightly larger, modestly elongated, elevated ch2 (realistic overlap!)
                r_base = rng.normal(10.6, 1.6)
                stretch = rng.normal(1.24, 0.15)
                rx = float(np.clip(r_base * np.sqrt(stretch), 7.5, 16.5))
                ry = float(np.clip(r_base / np.sqrt(stretch), 6.0, 13.0))
                i1 = float(rng.normal(86.0, 15.0))
                i2 = float(rng.normal(118.0, 18.0))

            theta = float(rng.uniform(0.0, np.pi))
            # Check bounding-box clearance quickly before painting
            pad_chk = int(np.ceil(max(rx, ry))) + 1
            sub = mask[max(0, int(cy) - pad_chk):min(h, int(cy) + pad_chk + 1),
                       max(0, int(cx) - pad_chk):min(w, int(cx) + pad_chk + 1)]
            if np.any(sub > 0):
                continue
            px = _paint_ellipse(mask, ch1, ch2, cell_id, cy, cx, ry, rx, theta, i1, i2, rng)
            if px >= 35:
                labels_map[cell_id] = is_act
                cell_id += 1
                placed += 1

        # Inject 2 border-touching cells per slide (artifact!)
        border_spots = [(4.0, float(rng.uniform(35, w - 35))), (h - 5.0, float(rng.uniform(35, w - 35)))]
        for by, bx in border_spots:
            px = _paint_ellipse(mask, ch1, ch2, cell_id, by, bx, 9.0, 11.0, 0.2, 85.0, 95.0, rng)
            if px > 0:
                labels_map[cell_id] = 0
                cell_id += 1

        # Inject 3 tiny debris specks per slide (area < 25 px, artifact!)
        debris_placed = 0
        for _ in range(40):
            if debris_placed >= 3:
                break
            dy_c = float(rng.uniform(18, h - 18))
            dx_c = float(rng.uniform(18, w - 18))
            if np.any(mask[int(dy_c) - 4:int(dy_c) + 5, int(dx_c) - 4:int(dx_c) + 5] > 0):
                continue
            px = _paint_ellipse(mask, ch1, ch2, cell_id, dy_c, dx_c, 2.0, 2.2, 0.0, 160.0, 150.0, rng)
            if 0 < px < 25:
                labels_map[cell_id] = 0
                cell_id += 1
                debris_placed += 1

        slides.append({
            "slide_id": slide_id,
            "mask": mask,
            "ch1": np.clip(ch1, 0.0, None),
            "ch2": np.clip(ch2, 0.0, None),
            "labels": labels_map,
        })

    return slides


def extract_cellpose_features(slide: dict) -> pd.DataFrame:
    """Extract morphology, intensity, ratio, and cKDTree spatial features from a mask."""
    mask = slide["mask"]
    ch1 = slide["ch1"]
    ch2 = slide["ch2"]
    labels_map = slide["labels"]
    h, w = mask.shape

    slices = find_objects(mask)
    rows = []
    for idx, sl in enumerate(slices):
        if sl is None:
            continue
        cell_id = idx + 1
        sub_mask = mask[sl] == cell_id
        area = int(sub_mask.sum())
        if area == 0:
            continue

        ys, xs = np.nonzero(sub_mask)
        y_abs = ys + sl[0].start
        x_abs = xs + sl[1].start
        cy = float(y_abs.mean())
        cx = float(x_abs.mean())

        # Approximate perimeter from 4-connected boundary pixels
        eroded = binary_erosion(sub_mask, border_value=0)
        boundary = sub_mask & (~eroded)
        perimeter = float(max(boundary.sum(), 1))
        circularity = float(np.clip(4.0 * np.pi * area / (perimeter ** 2), 0.0, 1.5))

        # Covariance eigenvalues give rotation-invariant major/minor axes
        if area >= 3:
            cov = np.cov(np.vstack([y_abs - cy, x_abs - cx]))
            eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))[::-1]
            major = 4.0 * np.sqrt(eigvals[0])
            minor = 4.0 * np.sqrt(eigvals[1])
            eccentricity = float(np.sqrt(max(0.0, 1.0 - eigvals[1] / eigvals[0])))
            aspect_ratio = float(major / minor)
        else:
            eccentricity = 0.0
            aspect_ratio = 1.0

        bbox_area = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)
        extent = float(area / max(bbox_area, 1))
        touches_border = bool(
            sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
        )

        vals1 = ch1[sl][sub_mask]
        vals2 = ch2[sl][sub_mask]
        c1_mean = float(vals1.mean())
        c2_mean = float(vals2.mean())
        c2_p90 = float(np.percentile(vals2, 90))
        c2_c1_ratio = float(c2_mean / max(c1_mean, 1e-6))

        rows.append({
            "slide_id": slide["slide_id"],
            "cell_id": cell_id,
            "cy": cy,
            "cx": cx,
            "area": area,
            "perimeter": perimeter,
            "circularity": circularity,
            "eccentricity": eccentricity,
            "aspect_ratio": aspect_ratio,
            "extent": extent,
            "touches_border": touches_border,
            "ch1_mean": c1_mean,
            "ch2_mean": c2_mean,
            "ch2_p90": c2_p90,
            "ch2_ch1_ratio": c2_c1_ratio,
            "y": labels_map.get(cell_id, 0),
        })

    df = pd.DataFrame(rows)
    if len(df) >= 2:
        tree = cKDTree(df[["cy", "cx"]].to_numpy())
        dists, _ = tree.query(df[["cy", "cx"]].to_numpy(), k=2)
        df["nn_dist"] = dists[:, 1]
    else:
        df["nn_dist"] = np.nan
    return df


def robust_slide_normalize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Apply per-slide median/MAD robust z-scoring (no cross-slide leakage)."""
    out = df.copy()
    for col in cols:
        new_col = f"{col}_znorm"
        out[new_col] = 0.0
        for slide_id, idx in out.groupby("slide_id").groups.items():
            vals = out.loc[idx, col].to_numpy(dtype=float)
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            scale = 1.4826 * mad if mad > 1e-6 else max(float(np.std(vals)), 1e-6)
            out.loc[idx, new_col] = (vals - med) / scale
    return out


def eval_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    cv,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float, float, list[np.ndarray]]:
    """Run CV and return mean/std ROC-AUC, mean/std PR-AUC, and test indices per fold."""
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)

    rocs, aps, test_splits = [], [], []
    for tr_idx, te_idx in cv.split(X, y, groups=groups):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", HistGradientBoostingClassifier(
                max_iter=140,
                max_depth=4,
                learning_rate=0.06,
                random_state=42,
            )),
        ])
        pipe.fit(X[tr_idx], y[tr_idx])
        probs = pipe.predict_proba(X[te_idx])[:, 1]
        rocs.append(float(roc_auc_score(y[te_idx], probs)))
        aps.append(float(average_precision_score(y[te_idx], probs)))
        test_splits.append(te_idx)

    return float(np.mean(rocs)), float(np.std(rocs)), float(np.mean(aps)), float(np.std(aps)), test_splits


def main() -> None:
    slides = simulate_cellpose_slides(seed=42)
    raw_df = pd.concat([extract_cellpose_features(s) for s in slides], ignore_index=True)

    # Automated QC: reject border-touching cells and tiny debris specks
    qc_fail_mask = raw_df["touches_border"] | (raw_df["area"] < 30)
    n_rejected = int(qc_fail_mask.sum())
    clean_df = raw_df.loc[~qc_fail_mask].copy().reset_index(drop=True)

    # Assert QC invariants
    assert n_rejected >= 15, f"Expected >= 15 artifacts caught across 8 slides, got {n_rejected}"
    assert int(clean_df["touches_border"].sum()) == 0, "Border-touching cells remained after QC!"
    assert bool((clean_df["area"] >= 30).all()), "Debris specks remained after QC!"

    # Per-slide robust normalization on intensity channels (no cross-slide leakage!)
    intensity_cols = ["ch1_mean", "ch2_mean", "ch2_p90"]
    norm_df = robust_slide_normalize(clean_df, intensity_cols)
    norm_df["marker_enrichment_z"] = norm_df["ch2_mean_znorm"] - norm_df["ch1_mean_znorm"]

    # Raw features rely on unnormalized intensities -> vulnerable to illumination batch drift!
    raw_features = ["ch1_mean", "ch2_mean", "ch2_p90", "area", "eccentricity"]
    # Normalized features combine per-slide robust intensities + enrichment + scale-invariant morphology + spatial context
    norm_features = [
        "ch1_mean_znorm",
        "ch2_mean_znorm",
        "ch2_p90_znorm",
        "marker_enrichment_z",
        "area",
        "circularity",
        "eccentricity",
        "aspect_ratio",
        "nn_dist",
    ]

    groups = norm_df["slide_id"].to_numpy()
    leaky_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    group_cv = StratifiedGroupKFold(n_splits=4)

    leaky_roc, leaky_roc_s, leaky_ap, leaky_ap_s, _ = eval_cv(norm_df, raw_features, leaky_cv, groups=None)
    hraw_roc, hraw_roc_s, hraw_ap, hraw_ap_s, _ = eval_cv(norm_df, raw_features, group_cv, groups=groups)
    hnorm_roc, hnorm_roc_s, hnorm_ap, hnorm_ap_s, _ = eval_cv(norm_df, norm_features, group_cv, groups=groups)

    # Assert quantitative lessons on leakage & batch normalization
    assert leaky_roc > hraw_roc + 0.03, (
        f"Expected leaky random CV ({leaky_roc:.3f}) to exceed raw group CV ({hraw_roc:.3f}) by >0.03"
    )
    assert hnorm_roc > hraw_roc + 0.02, (
        f"Expected normalized group CV ({hnorm_roc:.3f}) to beat raw group CV ({hraw_roc:.3f}) by >0.02"
    )
    assert hnorm_roc > 0.90, f"Expected normalized group ROC-AUC > 0.90, got {hnorm_roc:.3f}"
    assert hnorm_ap > 0.85, f"Expected normalized group PR-AUC > 0.85, got {hnorm_ap:.3f}"

    # Held-out permutation importances averaged across GroupKFold splits
    X_norm = norm_df[norm_features].to_numpy(dtype=float)
    y_all = norm_df["y"].to_numpy(dtype=int)
    imp_list = []
    for tr_idx, te_idx in group_cv.split(X_norm, y_all, groups=groups):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", HistGradientBoostingClassifier(
                max_iter=140,
                max_depth=4,
                learning_rate=0.06,
                random_state=42,
            )),
        ])
        pipe.fit(X_norm[tr_idx], y_all[tr_idx])
        pi = permutation_importance(
            pipe, X_norm[te_idx], y_all[te_idx],
            scoring="roc_auc", n_repeats=15, random_state=42,
        )
        imp_list.append(pi.importances_mean)
    mean_imp = np.mean(imp_list, axis=0)
    order = np.argsort(mean_imp)

    # 2D PCA for unsupervised morphological/intensity landscape
    X_pca = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(X_norm))

    # Plot 4-panel publication-style figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=150)

    # Panel A: Example FOV fluorescence + Cellpose mask contours (green=kept, red=QC rejected)
    ax = axes[0, 0]
    ex_slide = slides[4]
    ex_rgb = np.zeros((*ex_slide["mask"].shape, 3), dtype=float)
    c1_n = np.clip((ex_slide["ch1"] - np.percentile(ex_slide["ch1"], 2)) / (np.percentile(ex_slide["ch1"], 99.5) - np.percentile(ex_slide["ch1"], 2) + 1e-6), 0, 1)
    c2_n = np.clip((ex_slide["ch2"] - np.percentile(ex_slide["ch2"], 2)) / (np.percentile(ex_slide["ch2"], 99.5) - np.percentile(ex_slide["ch2"], 2) + 1e-6), 0, 1)
    ex_rgb[..., 0] = c2_n  # Red/magenta = activation marker ch2
    ex_rgb[..., 1] = 0.55 * c1_n
    ex_rgb[..., 2] = 0.85 * c1_n  # Cyan-blue = structural stain ch1
    ax.imshow(ex_rgb)

    ex_df = raw_df.loc[raw_df["slide_id"] == ex_slide["slide_id"]]
    kept_ids = set(ex_df.loc[~(ex_df["touches_border"] | (ex_df["area"] < 30)), "cell_id"])
    rej_ids = set(ex_df.loc[ex_df["touches_border"] | (ex_df["area"] < 30), "cell_id"])
    kept_contour = np.isin(ex_slide["mask"], list(kept_ids))
    rej_contour = np.isin(ex_slide["mask"], list(rej_ids))
    ax.contour(kept_contour, levels=[0.5], colors=["#38ef7d"], linewidths=1.1)
    if np.any(rej_contour):
        ax.contour(rej_contour, levels=[0.5], colors=["#ff4d4d"], linewidths=1.5, linestyles="dashed")
    ax.plot([], [], color="#38ef7d", lw=1.6, label=f"QC Retained ({len(kept_ids)})")
    ax.plot([], [], color="#ff4d4d", lw=1.6, ls="--", label=f"QC Rejected: border/debris ({len(rej_ids)})")
    ax.set_title(f"A. Example FOV ({ex_slide['slide_id']}) & Cellpose Mask QC")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=8.0, loc="lower right", facecolor="black", labelcolor="white", framealpha=0.65)

    # Panel B: 2D PCA single-cell space colored by phenotype
    ax = axes[0, 1]
    resting = y_all == 0
    activated = y_all == 1
    ax.scatter(X_pca[resting, 0], X_pca[resting, 1], s=26, alpha=0.72, color="#457b9d", edgecolor="white", lw=0.3, label=f"Resting (n={resting.sum()})")
    ax.scatter(X_pca[activated, 0], X_pca[activated, 1], s=26, alpha=0.72, color="#e63946", edgecolor="white", lw=0.3, label=f"Activated (n={activated.sum()})")
    ax.set_xlabel("PC 1 (Normalized Features)")
    ax.set_ylabel("PC 2 (Normalized Features)")
    ax.set_title(f"B. Single-Cell PCA Space ({len(clean_df)} QC-Passed Cells, 8 Slides)")
    ax.legend(fontsize=8.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel C: Slide-Leakage & Batch Normalization Comparison
    ax = axes[1, 0]
    labels = ["Leaky Random CV\n(Raw Features)", "Honest Group CV\n(Raw Features)", "Honest Group CV\n(Per-Slide Norm)"]
    rocs_m = [leaky_roc, hraw_roc, hnorm_roc]
    rocs_s = [leaky_roc_s, hraw_roc_s, hnorm_roc_s]
    aps_m = [leaky_ap, hraw_ap, hnorm_ap]
    aps_s = [leaky_ap_s, hraw_ap_s, hnorm_ap_s]

    x = np.arange(len(labels))
    w_bar = 0.34
    b1 = ax.bar(x - w_bar / 2, rocs_m, w_bar, yerr=rocs_s, capsize=4, color="#1d3557", alpha=0.9, edgecolor="black", label="ROC-AUC")
    b2 = ax.bar(x + w_bar / 2, aps_m, w_bar, yerr=aps_s, capsize=4, color="#2a9d8f", alpha=0.88, edgecolor="black", label="PR-AUC")
    for bar, m, s in zip(b1, rocs_m, rocs_s):
        ax.text(bar.get_x() + bar.get_width() / 2, min(m + s + 0.025, 1.07), f"{m:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for bar, m, s in zip(b2, aps_m, aps_s):
        ax.text(bar.get_x() + bar.get_width() / 2, min(m + s + 0.025, 1.07), f"{m:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.50, 1.15)
    ax.set_ylabel("Cross-Validation Score")
    ax.set_title("C. Slide Leakage vs. Per-Slide Robust Normalization")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Held-Out Permutation Importance
    ax = axes[1, 1]
    sorted_names = [norm_features[i] for i in order]
    sorted_vals = mean_imp[order]
    bar_colors = ["#e63946" if v > 0.02 else "#457b9d" for v in sorted_vals]
    ax.barh(sorted_names, sorted_vals, color=bar_colors, edgecolor="black", alpha=0.86)
    ax.axvline(0.0, color="black", lw=0.9)
    ax.set_xlabel("Mean Decrease in Held-Out Slide ROC-AUC")
    ax.set_title("D. Permutation Importance (StratifiedGroupKFold)")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Lab 07: Modeling Single Cells from Cellpose Masks, QC & Batch-Safe Validation",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(
        f"[lab07] PASS | raw={len(raw_df)} -> clean={len(clean_df)} (rejected={n_rejected}) | "
        f"leaky_raw_auc={leaky_roc:.3f} | honest_raw_auc={hraw_roc:.3f} | "
        f"honest_norm_auc={hnorm_roc:.3f} (PR-AUC={hnorm_ap:.3f}) | saved={OUTPUT_PATH.name}"
    )


if __name__ == "__main__":
    main()
