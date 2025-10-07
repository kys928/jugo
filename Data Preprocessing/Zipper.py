#!/usr/bin/env python3
# sample_crops_zip.py — randomly sample cropped title images and zip them for sharing
from pathlib import Path
import random, zipfile, csv, sys

# ---- optional tqdm ----
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x=None, total=None, desc=None, **kwargs):
        return x if x is not None else range(total or 0)

# ---- config ----
SRC_ROOT = Path("/workspace/Jugo/tmp_gt_crops")  # expects train/val/test/images
SPLITS   = ["train", "val", "test"]
IMAGES_SUBDIR = "images"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

N_TOTAL   = 150           # target count
SEED      = 42            # set to None for new randomness each run
STRATIFY  = True          # keep a balance across splits if possible

OUT_ZIP   = Path("/workspace/Jugo/exports/title_crops_sample.zip")
OUT_CSV   = Path("/workspace/Jugo/exports/title_crops_sample_manifest.csv")

def find_crops(src_root: Path):
    by_split = {s: [] for s in SPLITS}
    for split in SPLITS:
        img_dir = src_root / split 
        if not img_dir.exists():
            print(f"[WARN] missing: {img_dir}")
            continue
        for p in img_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                by_split[split].append(p)
    return by_split

def pick_samples(by_split: dict, n_total: int, stratify: bool, seed=None):
    rng = random.Random(seed)
    # flatten if no stratify
    if not stratify:
        all_files = [p for lst in by_split.values() for p in lst]
        rng.shuffle(all_files)
        return all_files[:n_total]

    # stratified: aim for ~equal per split, but don’t exceed availability
    per_split_target = max(1, n_total // max(1, sum(1 for s in SPLITS if by_split[s])))
    chosen = []
    leftovers = []
    for s in SPLITS:
        files = by_split[s][:]
        rng.shuffle(files)
        take = min(per_split_target, len(files))
        chosen += files[:take]
        leftovers += files[take:]
    # top up if under target
    if len(chosen) < n_total and leftovers:
        rng.shuffle(leftovers)
        need = n_total - len(chosen)
        chosen += leftovers[:need]
    return chosen[:n_total]

def main():
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)

    by_split = find_crops(SRC_ROOT)
    total_avail = sum(len(v) for v in by_split.values())
    if total_avail == 0:
        sys.exit("[ERR] No cropped images found under Dataset2/{train,val,test}/images.")

    sample = pick_samples(by_split, N_TOTAL, STRATIFY, seed=SEED)
    if not sample:
        sys.exit("[ERR] Sampling failed (no images matched).")

    # write zip
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in tqdm(sample, desc=f"[zip] {OUT_ZIP.name}"):
            # store a tidy relative path: split/filename.ext
            split = next((s for s in SPLITS if f"/{s}/" in str(p).replace("\\","/")), "misc")
            arcname = f"{split}/{p.name}"
            try:
                zf.write(p, arcname=arcname)
            except Exception as e:
                print(f"[WARN] failed to add {p}: {e}")

    # write manifest
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split","image_path","archived_as"])
        for p in sample:
            split = next((s for s in SPLITS if f"/{s}/" in str(p).replace("\\","/")), "misc")
            archived_as = f"{split}/{p.name}"
            w.writerow([split, str(p), archived_as])

    print(f"[DONE] Zipped {len(sample)} images → {OUT_ZIP}")
    print(f"[DONE] Manifest → {OUT_CSV}")
    print("Tip: set SEED=None for a different random draw each run; set STRATIFY=False for pure global random.")

if __name__ == "__main__":
    main()
