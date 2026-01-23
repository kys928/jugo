#!/usr/bin/env python3
"""
clean_dashboards.py

- Loads:
    data/ibcs_charts_py/ibcs_title_ground_truth.csv
    data/bad_charts_py/bad_title_ground_truth.csv

- Performs:
    * File-existence checks (image + label)
    * YOLO coord sanity (clip to [0,1])
    * Duplicate removal (exact duplicates via MD5)
    * Near-duplicate removal (simple perceptual hash)
    * Abnormal size/aspect-ratio removal (IQR-based outlier filter)

- Outputs:
    data/processed/all_dashboards_clean.csv
"""

import hashlib
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image

# ---------------- CONFIG ----------------
GOOD_ROOT = Path(r"C:/Katerina/Semester 3/test_clone/jugo/data/data/ibcs_charts_py")
BAD_ROOT  = Path(r"C:/Katerina/Semester 3/test_clone/jugo/data/data/bad_charts_py")

GOOD_CSV = GOOD_ROOT / "ibcs_title_ground_truth.csv"
BAD_CSV  = BAD_ROOT  / "bad_title_ground_truth.csv"

OUT_CSV  = Path(r"C:/Katerina/Semester 3/test_clone/jugo/data/processed/all_dashboards_clean.csv")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# -------------- HELPERS -----------------

def check_file_exists(path: str) -> bool:
    return Path(path).is_file()


def yolo_to_pixel_box(xc, yc, w, h, img_w, img_h):
    """Convert YOLO normalized coords -> pixel coords (top-left, bottom-right)."""
    xc_px = xc * img_w
    yc_px = yc * img_h
    w_px  = w * img_w
    h_px  = h * img_h

    x_min = xc_px - w_px / 2.0
    x_max = xc_px + w_px / 2.0
    y_min = yc_px - h_px / 2.0
    y_max = yc_px + h_px / 2.0

    return x_min, y_min, x_max, y_max


def compute_md5(path: str) -> str:
    """MD5 hash of the image bytes (exact duplicates)."""
    h = hashlib.md5()
    p = Path(path)
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_perceptual_fp(path: str) -> str:
    """
    Very simple perceptual fingerprint:
    - convert to grayscale
    - resize to 16x16
    - threshold by mean -> binary pattern
    Returns a string you can group on to find near-duplicates.
    """
    p = Path(path)
    img = Image.open(p).convert("L")
    img = img.resize((16, 16), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    mean = arr.mean()
    fp = (arr > mean).astype(np.uint8)
    # flatten to "010101..." string
    return "".join(fp.flatten().astype(str))


def compute_image_meta(path: str):
    """Return (width, height, aspect_ratio, n_pixels) for an image."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    aspect = w / h if h != 0 else 0.0
    n_pixels = w * h
    return w, h, aspect, n_pixels


def iqr_bounds(series: pd.Series, k: float = 1.5):
    """Return (lower, upper) bounds using IQR rule."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return lower, upper


# -------------- LOAD + TAG GROUPS --------------

def load_group(csv_path: Path, root: Path, is_compliant: int):
    """
    Load one group (good/bad), rebuild image/label paths from filenames,
    and tag with is_compliant.
    """
    df = pd.read_csv(csv_path)

    needed = ["image_path", "label_path", "xc_norm", "yc_norm", "w_norm", "h_norm"]
    for c in needed:
        if c not in df.columns:
            raise ValueError(f"{c} missing in {csv_path}")

    # Take just the filename from whatever is in the CSV
    df["image_filename"] = df["image_path"].apply(lambda p: Path(str(p)).name)
    df["label_filename"] = df["label_path"].apply(lambda p: Path(str(p)).name)

    # Rebuild full paths based on known folder structure
    df["image_path"] = df["image_filename"].apply(
        lambda name: str(root / "images" / name)
    )
    df["label_path"] = df["label_filename"].apply(
        lambda name: str(root / "labels" / name)
    )

    df["is_compliant"] = is_compliant
    return df


def main():
    # ---- 1. Load & merge ----
    print("[info] Loading CSVs...")
    good_df = load_group(GOOD_CSV, GOOD_ROOT, is_compliant=1)
    bad_df  = load_group(BAD_CSV,  BAD_ROOT,  is_compliant=0)

    all_df = pd.concat([good_df, bad_df], ignore_index=True)
    print(f"[info] Total dashboards (raw): {len(all_df)}")

    # ---- 2. Basic existence checks ----
    print("[info] Checking file existence...")
    all_df["image_exists"] = all_df["image_path"].apply(check_file_exists)
    all_df["label_exists"] = all_df["label_path"].apply(check_file_exists)

    missing_images = all_df[~all_df["image_exists"]]
    missing_labels = all_df[~all_df["label_exists"]]

    if len(missing_images):
        print(f"[WARN] Missing images: {len(missing_images)}")
    if len(missing_labels):
        print(f"[WARN] Missing labels: {len(missing_labels)}")

    all_df = all_df[all_df["image_exists"] & all_df["label_exists"]].copy()
    print(f"[info] After removing missing files: {len(all_df)} rows")

    # ---- 3. YOLO coord sanity (clip to [0,1]) ----
    print("[info] Checking YOLO coord ranges...")
    for col in ["xc_norm", "yc_norm", "w_norm", "h_norm"]:
        out_of_range = ((all_df[col] < 0) | (all_df[col] > 1)).sum()
        if out_of_range:
            print(f"[WARN] {col}: {out_of_range} values outside [0,1]")
        all_df[col] = all_df[col].clip(0.0, 1.0)

    # ---- 4. Compute image metadata ----
    print("[info] Computing image sizes & aspect ratios...")
    metas = all_df["image_path"].apply(compute_image_meta)
    all_df["img_w"]        = metas.apply(lambda t: t[0])
    all_df["img_h"]        = metas.apply(lambda t: t[1])
    all_df["aspect_ratio"] = metas.apply(lambda t: t[2])
    all_df["n_pixels"]     = metas.apply(lambda t: t[3])

    # ---- 5. Compute hashes (duplicates / near-duplicates) ----
    print("[info] Computing MD5 hashes for exact duplicate detection...")
    all_df["img_md5"] = all_df["image_path"].apply(compute_md5)

    print("[info] Computing perceptual fingerprints for near-duplicates...")
    all_df["img_fp"] = all_df["image_path"].apply(compute_perceptual_fp)

    # exact duplicates: same md5
    dup_mask = all_df.duplicated("img_md5", keep="first")
    n_dup = dup_mask.sum()
    print(f"[info] Exact duplicate images (MD5): {n_dup}")

    # near-duplicates: same perceptual fingerprint but not already exact dup
    near_dup_mask = all_df.duplicated("img_fp", keep="first") & ~dup_mask
    n_near_dup = near_dup_mask.sum()
    print(f"[info] Near-duplicate images (perceptual): {n_near_dup}")

    # remove both
    all_df = all_df[~dup_mask & ~near_dup_mask].copy()
    print(f"[info] After removing duplicates + near-duplicates: {len(all_df)} rows")

    # ---- 6. Abnormal size / aspect ratio filter ----
    print("[info] Filtering abnormal size / aspect ratio (IQR)...")

    # size outliers
    size_lo, size_hi = iqr_bounds(all_df["n_pixels"])
    aspect_lo, aspect_hi = iqr_bounds(all_df["aspect_ratio"])

    size_outlier_mask = (all_df["n_pixels"] < size_lo) | (all_df["n_pixels"] > size_hi)
    aspect_outlier_mask = (all_df["aspect_ratio"] < aspect_lo) | (all_df["aspect_ratio"] > aspect_hi)

    n_size_out = size_outlier_mask.sum()
    n_aspect_out = aspect_outlier_mask.sum()

    print(f"[info] Size outliers: {n_size_out}")
    print(f"[info] Aspect-ratio outliers: {n_aspect_out}")

    abnormal_mask = size_outlier_mask | aspect_outlier_mask
    all_df = all_df[~abnormal_mask].copy()
    print(f"[info] After removing abnormal size/aspect: {len(all_df)} rows")

    # ---- 7. Save final cleaned CSV ----
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    all_df = all_df.drop(
        columns=[
            "image_exists", "label_exists",
            "image_filename", "label_filename",
            "img_md5", "img_fp",
        ],
        errors="ignore"
    )

    all_df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"[ok] Cleaned CSV saved to: {OUT_CSV}")


if __name__ == "__main__":
    main()