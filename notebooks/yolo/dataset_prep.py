#!/usr/bin/env python3
"""
prepare_yolo_datasets.py

Reads:
    data/processed/all_dashboards_clean.csv

Creates two YOLO-style datasets:
    - data/yolo_titles_phase1  (only compliant images)
    - data/yolo_titles_all     (all images)

Each has:
    train/images, train/labels
    val/images,   val/labels
    test/images,  test/labels
"""

from pathlib import Path
import shutil
import numpy as np
import pandas as pd

# ----------- CONFIG -----------
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # adjust if script is elsewhere
CSV_PATH     = PROJECT_ROOT / "data" / "processed" / "all_dashboards_clean.csv"

OUT_PHASE1   = PROJECT_ROOT / "data" / "yolo_titles_phase1"
OUT_ALL      = PROJECT_ROOT / "data" / "yolo_titles_all"

RANDOM_SEED  = 42
TRAIN_FRAC   = 0.7
VAL_FRAC     = 0.15    # test will get the rest
# ------------------------------


def make_dirs(root: Path):
    for split in ["train", "val", "test"]:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)


def copy_row(row, root: Path):
    split = row["split"]   # "train", "val", or "test"
    img_src = Path(row["image_path"])
    lbl_src = Path(row["label_path"])

    img_dst = root / split / "images" / img_src.name
    lbl_dst = root / split / "labels" / lbl_src.name

    # copy2 preserves timestamps; copy is also fine
    shutil.copy2(img_src, img_dst)
    shutil.copy2(lbl_src, lbl_dst)


def main():
    df = pd.read_csv(CSV_PATH)

    # sanity check
    needed = ["image_path", "label_path", "is_compliant"]
    for c in needed:
        if c not in df.columns:
            raise ValueError(f"{c} missing in {CSV_PATH}")

    # 1) Create a single global split over ALL dashboards
    print(f"[info] Loaded {len(df)} rows from {CSV_PATH}")
    rng = np.random.default_rng(RANDOM_SEED)
    perm = rng.permutation(len(df))

    n_total = len(df)
    n_train = int(TRAIN_FRAC * n_total)
    n_val   = int(VAL_FRAC * n_total)
    n_test  = n_total - n_train - n_val

    split_labels = np.array(["train"] * n_total, dtype=object)
    split_labels[perm[n_train:n_train + n_val]] = "val"
    split_labels[perm[n_train + n_val:]]       = "test"

    df["split"] = split_labels

    print(f"[info] Split sizes (all): "
          f"train={sum(df['split']=='train')}, "
          f"val={sum(df['split']=='val')}, "
          f"test={sum(df['split']=='test')}")

    # 2) Phase 1 dataset: only compliant dashboards
    df_phase1 = df[df["is_compliant"] == 1].copy()
    print(f"[info] Phase 1 (compliant only): {len(df_phase1)} rows")

    # 3) Phase 2 dataset: all dashboards
    df_all = df.copy()
    print(f"[info] Phase 2 (all): {len(df_all)} rows")

    # 4) Create output dirs
    make_dirs(OUT_PHASE1)
    make_dirs(OUT_ALL)

    # 5) Copy files for Phase 1
    print("[info] Copying Phase 1 (compliant) files...")
    for _, row in df_phase1.iterrows():
        copy_row(row, OUT_PHASE1)

    # 6) Copy files for Phase 2 (all)
    print("[info] Copying Phase 2 (all) files...")
    for _, row in df_all.iterrows():
        copy_row(row, OUT_ALL)

    print("[ok] YOLO datasets created:")
    print("   Phase 1:", OUT_PHASE1)
    print("   Phase 2:", OUT_ALL)


if __name__ == "__main__":
    main()

