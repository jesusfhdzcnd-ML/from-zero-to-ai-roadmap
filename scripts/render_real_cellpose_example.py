"""Render a 3-panel summary figure and feature table from a real Cellpose output.

Supports either:
  1. A Cellpose `*_seg.npy` archive containing `img` and `masks`:
       python scripts/render_real_cellpose_example.py --seg sample_seg.npy
  2. A separate microscopy image + integer label mask:
       python scripts/render_real_cellpose_example.py --image raw.tif --mask masks.png

Uses only standard repo dependencies (numpy, scipy, pandas, matplotlib, Pillow).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, find_objects
from scipy.spatial import cKDTree


def load_image_and_mask(
    seg_path: Path | None,
    image_path: Path | None,
    mask_path: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    if seg_path is not None:
        data = np.load(seg_path, allow_pickle=True).item()
        img = np.asarray(data["img"], dtype=float)
        mask = np.asarray(data["masks"], dtype=np.int32)
        return img, mask

    if image_path is None or mask_path is None:
        raise ValueError("Provide either --seg OR both --image and --mask.")

    img = np.asarray(Image.open(image_path), dtype=float)
    mask = np.asarray(Image.open(mask_path), dtype=np.int32)
    return img, mask


def to_display_image(img: np.ndarray) -> np.ndarray:
    """Normalize 2D grayscale, (C, H, W), or (H, W, C) image into displayable [0, 1]."""
    arr = img.astype(float)
    if arr.ndim == 3 and arr.shape[0] <= 4 and arr.shape[0] < min(arr.shape[1], arr.shape[2]):
        arr = np.moveaxis(arr, 0, -1)

    def norm_channel(ch: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(ch, [1.0, 99.5])
        if hi <= lo:
            return np.zeros_like(ch)
        return np.clip((ch - lo) / (hi - lo), 0.0, 1.0)

    if arr.ndim == 2:
        return norm_channel(arr)
    if arr.shape[-1] == 1:
        return norm_channel(arr[..., 0])
    if arr.shape[-1] == 2:
        out = np.zeros((*arr.shape[:2], 3), dtype=float)
        c0 = norm_channel(arr[..., 0])
        c1 = norm_channel(arr[..., 1])
        out[..., 0] = c1
        out[..., 1] = 0.6 * c0
        out[..., 2] = 0.9 * c0
        return out
    out = np.zeros((*arr.shape[:2], 3), dtype=float)
    for k in range(3):
        out[..., k] = norm_channel(arr[..., k])
    return out


def to_intensity_map(img: np.ndarray) -> np.ndarray:
    arr = img.astype(float)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[0] <= 4 and arr.shape[0] < min(arr.shape[1], arr.shape[2]):
        return arr.mean(axis=0)
    return arr.mean(axis=-1)


def radial_fourier_ratios(y_abs: np.ndarray, x_abs: np.ndarray, cy: float, cx: float, n_bins: int = 36) -> tuple[float, float]:
    """Compute normalized radial FFT harmonics (k=2, k=3) as lightweight contour descriptors."""
    dy = y_abs - cy
    dx = x_abs - cx
    angles = np.arctan2(dy, dx)
    radii = np.hypot(dy, dx)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    profile = np.full(n_bins, np.nan, dtype=float)
    for i in range(n_bins):
        in_bin = (angles >= edges[i]) & (angles < edges[i + 1])
        if np.any(in_bin):
            profile[i] = float(np.max(radii[in_bin]))
    valid = np.isfinite(profile)
    if valid.sum() < 8:
        return 0.0, 0.0
    if not np.all(valid):
        idx = np.arange(n_bins)
        profile = np.interp(idx, idx[valid], profile[valid])
    spec = np.abs(np.fft.rfft(profile))
    dc = max(float(spec[0]), 1e-6)
    return float(spec[2] / dc), float(spec[3] / dc)


def extract_features(
    mask: np.ndarray,
    intensity: np.ndarray,
    pixel_size_um: float,
    min_area_px: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    h, w = mask.shape
    slices = find_objects(mask)
    rows = []
    for idx, sl in enumerate(slices):
        if sl is None:
            continue
        cid = idx + 1
        sub = mask[sl] == cid
        area_px = int(sub.sum())
        if area_px == 0:
            continue

        ys, xs = np.nonzero(sub)
        y_abs = ys + sl[0].start
        x_abs = xs + sl[1].start
        cy, cx = float(y_abs.mean()), float(x_abs.mean())

        boundary = sub & (~binary_erosion(sub, border_value=0))
        by, bx = np.nonzero(boundary)
        by_abs = by + sl[0].start
        bx_abs = bx + sl[1].start
        perim_px = float(max(len(by_abs), 1))
        circularity = float(np.clip(4.0 * np.pi * area_px / (perim_px ** 2), 0.0, 1.5))

        if area_px >= 3:
            cov = np.cov(np.vstack([y_abs - cy, x_abs - cx]))
            eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))[::-1]
            ecc = float(np.sqrt(max(0.0, 1.0 - eigvals[1] / eigvals[0])))
            aspect = float(np.sqrt(eigvals[0] / eigvals[1]))
        else:
            ecc, aspect = 0.0, 1.0

        f2, f3 = radial_fourier_ratios(by_abs, bx_abs, cy, cx)
        touches_border = bool(sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w)
        vals = intensity[sl][sub]

        rows.append({
            "cell_id": cid,
            "cy": cy,
            "cx": cx,
            "area_px": area_px,
            "area_um2": area_px * (pixel_size_um ** 2),
            "circularity": circularity,
            "eccentricity": ecc,
            "aspect_ratio": aspect,
            "radial_fft_k2": f2,
            "radial_fft_k3": f3,
            "intensity_mean": float(vals.mean()),
            "touches_border": touches_border,
            "qc_pass": (not touches_border) and (area_px >= min_area_px),
        })

    all_df = pd.DataFrame(rows)
    if all_df.empty:
        return all_df, all_df

    clean_df = all_df.loc[all_df["qc_pass"]].copy().reset_index(drop=True)
    if len(clean_df) >= 2:
        coords = clean_df[["cy", "cx"]].to_numpy() * pixel_size_um
        dists, _ = cKDTree(coords).query(coords, k=2)
        clean_df["nn_dist_um"] = dists[:, 1]
    else:
        clean_df["nn_dist_um"] = np.nan
    return all_df, clean_df


def render_figure(
    img: np.ndarray,
    mask: np.ndarray,
    all_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    output_path: Path,
    title: str,
    pixel_size_um: float,
) -> None:
    disp = to_display_image(img)
    kept_ids = set(clean_df["cell_id"].tolist())
    rej_ids = set(all_df.loc[~all_df["qc_pass"], "cell_id"].tolist())

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=150)

    # Panel A: Raw microscopy image
    ax = axes[0]
    if disp.ndim == 2:
        ax.imshow(disp, cmap="gray")
    else:
        ax.imshow(disp)
    ax.set_title("A. Raw Microscopy Input")
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel B: Cellpose mask contours with QC overlay
    ax = axes[1]
    if disp.ndim == 2:
        ax.imshow(disp, cmap="gray")
    else:
        ax.imshow(disp)
    kept_mask = np.isin(mask, list(kept_ids))
    rej_mask = np.isin(mask, list(rej_ids))
    if np.any(kept_mask):
        ax.contour(kept_mask, levels=[0.5], colors=["#2a9d8f"], linewidths=1.1)
    if np.any(rej_mask):
        ax.contour(rej_mask, levels=[0.5], colors=["#c84b31"], linewidths=1.3, linestyles="dashed")
    ax.plot([], [], color="#2a9d8f", lw=1.6, label=f"QC retained ({len(kept_ids)})")
    ax.plot([], [], color="#c84b31", lw=1.6, ls="--", label=f"QC rejected ({len(rej_ids)})")
    ax.set_title("B. Cellpose Masks & QC Filter")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=8.0, loc="lower right", facecolor="black", labelcolor="white", framealpha=0.7)

    # Panel C: Feature scatter (area vs eccentricity, colored by radial k=2 harmonic)
    ax = axes[2]
    area_col = "area_um2" if pixel_size_um != 1.0 else "area_px"
    unit_label = "Area (um^2)" if pixel_size_um != 1.0 else "Area (px)"
    if not clean_df.empty:
        sc = ax.scatter(
            clean_df[area_col],
            clean_df["eccentricity"],
            c=clean_df["radial_fft_k2"],
            cmap="viridis",
            s=32,
            alpha=0.85,
            edgecolor="white",
            lw=0.3,
        )
        fig.colorbar(sc, ax=ax, label="Normalized radial FFT k=2")
    ax.set_xlabel(unit_label)
    ax.set_ylabel("Eccentricity")
    ax.set_title("C. Extracted Single-Cell Features")
    ax.grid(alpha=0.25)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a 3-panel summary from a Cellpose output.")
    parser.add_argument("--seg", type=Path, default=None, help="Path to Cellpose *_seg.npy file.")
    parser.add_argument("--image", type=Path, default=None, help="Path to microscopy image (TIFF/PNG).")
    parser.add_argument("--mask", type=Path, default=None, help="Path to Cellpose integer label mask.")
    parser.add_argument("--pixel-size-um", type=float, default=1.0, help="Micrometers per pixel (default: 1.0).")
    parser.add_argument("--min-area", type=int, default=30, help="Minimum mask area in pixels for QC (default: 30).")
    parser.add_argument("--title", type=str, default="Anonymized Cellpose Single-Cell Example", help="Figure title.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assets/real_cellpose_example.png"),
        help="Output PNG path (default: assets/real_cellpose_example.png).",
    )
    args = parser.parse_args()

    img, mask = load_image_and_mask(args.seg, args.image, args.mask)
    intensity = to_intensity_map(img)
    all_df, clean_df = extract_features(mask, intensity, args.pixel_size_um, args.min_area)
    if all_df.empty:
        raise SystemExit("No cell masks (> 0) found in input.")

    render_figure(img, mask, all_df, clean_df, args.output, args.title, args.pixel_size_um)

    unit = "um^2" if args.pixel_size_um != 1.0 else "px"
    area_col = "area_um2" if args.pixel_size_um != 1.0 else "area_px"
    print(f"Saved figure to: {args.output}")
    print(f"Detected objects: {len(all_df)} | QC retained: {len(clean_df)} | QC rejected: {len(all_df) - len(clean_df)}\n")
    print("| Metric | Median | IQR (25th-75th) |")
    print("| :--- | ---: | ---: |")
    for col, label in [
        (area_col, f"Area ({unit})"),
        ("circularity", "Circularity"),
        ("eccentricity", "Eccentricity"),
        ("radial_fft_k2", "Radial FFT k=2"),
        ("radial_fft_k3", "Radial FFT k=3"),
        ("intensity_mean", "Mean intensity"),
        ("nn_dist_um", "Nearest-neighbor dist"),
    ]:
        if col in clean_df.columns and clean_df[col].notna().any():
            vals = clean_df[col].dropna()
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            print(f"| {label} | {q50:.3f} | {q25:.3f} - {q75:.3f} |")


if __name__ == "__main__":
    main()
