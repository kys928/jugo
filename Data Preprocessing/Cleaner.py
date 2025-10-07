#!/usr/bin/env python3
# Cleaner.py — Light, resumable cleaning of /workspace/Jugo/Merged -> /workspace/Jugo/Cleaned (flat)
# - Skips files already present in OUT_DIR (default)
# - Optional: --overwrite to replace existing outputs
# - Optional: --dry-run to see what would be kept/skipped without copying
# - Optional: --enforce-title (relaxed) and --dedupe (near-dup via phash)

from pathlib import Path
from typing import Optional, Tuple, List
import shutil, os, argparse
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Try OpenCV; fall back if missing
try:
    import cv2
except Exception:
    cv2 = None

try:
    import imagehash
except Exception:
    imagehash = None

IN_DIR  = Path("/workspace/Jugo/Merged")    # flat input
OUT_DIR = Path("/workspace/Jugo/Cleaned")   # flat output

# Raster formats (SVG skipped here)
EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# Light thresholds
MIN_W, MIN_H     = 320, 240
ASPECT_MAX       = 6.0
ASPECT_MIN       = 1.0 / ASPECT_MAX
TITLE_BAND_FRAC  = 0.12
ENTROPY_MIN      = 2.0   # only enforced with --enforce-title
LAPL_VAR_MIN     = 5.0   # only enforced with --enforce-title
TEXT_COMP_MIN    = 5     # only enforced with --enforce-title (if cv2)

def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def list_images(root: Path) -> List[Path]:
    # Merged is flat; no recursion needed
    return [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in EXTS]

def pil_read(path: Path) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None

def np_gray(im: Image.Image) -> np.ndarray:
    arr = np.array(im)
    if arr.ndim == 3:
        if cv2 is not None:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        return np.dot(arr[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
    return arr

def crop_title_band(gray: np.ndarray) -> np.ndarray:
    h = gray.shape[0]
    band_h = max(1, int(h * TITLE_BAND_FRAC))
    return gray[:band_h, :]

def entropy(img_gray: np.ndarray) -> float:
    hist = np.bincount(img_gray.flatten(), minlength=256).astype(np.float64)
    p = hist / (img_gray.size + 1e-9)
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())

def laplacian_var(img_gray: np.ndarray) -> float:
    if cv2 is None:
        gy, gx = np.gradient(img_gray.astype(np.float32))
        mag = np.sqrt(gx*gx + gy*gy)
        return float(np.var(mag))
    lap = cv2.Laplacian(img_gray, cv2.CV_64F)
    return float(lap.var())

def textish_components_count(band: np.ndarray) -> int:
    if cv2 is None: return 0
    th = cv2.adaptiveThreshold(band, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 15, 10)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=1)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = 0; h, w = band.shape[:2]; area_total = h*w
    for cnt in cnts:
        x,y,ww,hh = cv2.boundingRect(cnt); area = ww*hh
        if area < 2 or area > 0.03*area_total: continue
        ar = ww / max(1,hh)
        if 0.2 <= ar <= 10.0: c += 1
    return c

def analyze_title_band(im: Image.Image) -> Tuple[float,float,int]:
    g = np_gray(im); band = crop_title_band(g)
    return entropy(band), laplacian_var(band), textish_components_count(band)

def phash(im: Image.Image) -> Optional[str]:
    if imagehash is None: return None
    try: return str(imagehash.phash(im))
    except Exception: return None

def copy_preserve_name(src: Path, dst_dir: Path, overwrite: bool) -> bool:
    """Copy src -> dst_dir/src.name. Return True if copied, False if skipped due to existing and not overwriting."""
    ensure_dir(dst_dir)
    out = dst_dir / src.name
    if out.exists() and not overwrite:
        return False
    # shutil.copy2 overwrites when target exists
    shutil.copy2(src, out)
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enforce-title", dest="enforce_title", action="store_true",
                    help="Also filter by relaxed title readability thresholds (entropy/laplacian/textish).")
    ap.add_argument("--dedupe", action="store_true",
                    help="Remove near-duplicates using perceptual hash (needs 'imagehash').")
    ap.add_argument("--overwrite", action="store_true",
                    help="Overwrite files that already exist in the output (default: skip-existing).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Do not copy; just report what would be kept/skipped.")
    args = ap.parse_args()

    if not IN_DIR.exists():
        print(f"[ERROR] Input dir not found: {IN_DIR}"); return
    ensure_dir(OUT_DIR)

    files = list_images(IN_DIR)
    print(f"[INFO] Found {len(files)} file(s) in {IN_DIR}")

    # Build set of already cleaned filenames for fast resume
    out_existing = set(p.name for p in OUT_DIR.iterdir() if p.is_file())
    print(f"[INFO] Existing in output (will skip): {len(out_existing)}")

    kept = 0
    skipped = 0
    skipped_existing = 0
    dup_skipped = 0
    processed = 0

    # If dedupe is requested, keep hashes of what we keep in this run only
    hashes = []

    for i, f in enumerate(files, 1):
        # Resume: skip if already produced
        if f.name in out_existing and not args.overwrite:
            skipped_existing += 1
            processed += 1
            if i % 500 == 0 or i == len(files):
                print(f"  {i}/{len(files)}... kept={kept}, skipped={skipped}, existing={skipped_existing}, dup={dup_skipped}")
            continue

        im = pil_read(f)
        if im is None:
            skipped += 1; processed += 1
            if i % 500 == 0 or i == len(files):
                print(f"  {i}/{len(files)}... kept={kept}, skipped={skipped}, existing={skipped_existing}, dup={dup_skipped}")
            continue

        w, h = im.size
        if w < MIN_W or h < MIN_H:
            skipped += 1; processed += 1
            if i % 500 == 0 or i == len(files):
                print(f"  {i}/{len(files)}... kept={kept}, skipped={skipped}, existing={skipped_existing}, dup={dup_skipped}")
            continue

        ar = w / max(1, h)
        if ar > ASPECT_MAX or ar < ASPECT_MIN:
            skipped += 1; processed += 1
            if i % 500 == 0 or i == len(files):
                print(f"  {i}/{len(files)}... kept={kept}, skipped={skipped}, existing={skipped_existing}, dup={dup_skipped}")
            continue

        if args.enforce_title:
            ent, lapv, comps = analyze_title_band(im)
            title_ok = (ent >= ENTROPY_MIN) or (lapv >= LAPL_VAR_MIN)
            if cv2 is not None:
                title_ok = title_ok or (comps >= TEXT_COMP_MIN)
            if not title_ok:
                skipped += 1; processed += 1
                if i % 500 == 0 or i == len(files):
                    print(f"  {i}/{len(files)}... kept={kept}, skipped={skipped}, existing={skipped_existing}, dup={dup_skipped}")
                continue

        if args.dedupe:
            p = phash(im)
            if p:
                is_dup = False
                for mph, _ in hashes:
                    if sum(a != b for a, b in zip(p, mph)) <= 3:
                        is_dup = True; break
                if is_dup:
                    dup_skipped += 1; processed += 1
                    if i % 500 == 0 or i == len(files):
                        print(f"  {i}/{len(files)}... kept={kept}, skipped={skipped}, existing={skipped_existing}, dup={dup_skipped}")
                    continue
                hashes.append((p, f.name))

        if args.dry_run:
            kept += 1; processed += 1
        else:
            copied = copy_preserve_name(f, OUT_DIR, overwrite=args.overwrite)
            if copied:
                kept += 1
                # Mark as existing so a later re-check in same run won't recopy
                out_existing.add(f.name)
            else:
                skipped_existing += 1
            processed += 1

        if i % 500 == 0 or i == len(files):
            print(f"  {i}/{len(files)}... kept={kept}, skipped={skipped}, existing={skipped_existing}, dup={dup_skipped}")

    print("\n=== clean_merged_light (resumable) summary ===")
    print(f"Input             : {IN_DIR}")
    print(f"Output            : {OUT_DIR}")
    print(f"Total input files : {len(files)}")
    print(f"Kept (this run)   : {kept}")
    print(f"Skipped (rules)   : {skipped}")
    print(f"Skipped (existing): {skipped_existing}")
    print(f"Skipped (dupes)   : {dup_skipped}")
