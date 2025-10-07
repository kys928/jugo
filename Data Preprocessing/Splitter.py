#!/usr/bin/env python3
# Splitter.py — grouped + (approx) stratified train/val/test split for YOLO datasets
# Path assumptions (flexible):
#   ROOT=/workspace/Jugo/Dataset (default)
#   Images in ROOT/images/**  OR directly in ROOT/**
#   Labels in ROOT/labels/**  (created if missing)
#
# Output:
#   ROOT/{train,val,test}/{images,labels}/... (preserves relative subfolders)
#   ROOT/sanity_report.csv
#   ROOT/split_summary.json
#
# Stratification:
# - Default stratum = has_title (presence of class --title_class_id in label)
# - If a compliance CSV is found (via --compliance_csv, or ROOT/compliance.csv,
#   or /workspace/Jugo/compliance.csv), stratum becomes (has_title | compliance)
#
# Grouping:
# - Default group = top-level folder under images/ (to reduce leakage).
# - If only one group exists, we fall back to stratified (non-group) splits.
# - If compliance is available and we’re flat, we also use compliance as group.

import os, sys, csv, json, random, shutil
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import argparse
import numpy as np
import pandas as pd
from PIL import Image

from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, ShuffleSplit

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# ------------- Helpers -------------
def find_images(images_dir: Path) -> List[Path]:
    return sorted([p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])

def rel_to(path: Path, base: Path) -> Path:
    return path.resolve().relative_to(base.resolve())

def label_for_image(labels_root: Path, images_root: Path, image_path: Path) -> Path:
    rel = rel_to(image_path, images_root)
    return labels_root / rel.with_suffix(".txt")

def load_compliance_map(csv_path: Optional[Path]) -> Dict[str, str]:
    if not csv_path or not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    col_img = next((c for c in df.columns if c.lower() in {"image","img","path","file","filename","basename"}), None)
    col_cmp = next((c for c in df.columns if "compliance" in c.lower() or c.lower() in {"label","target","y"}), None)
    if not col_img or not col_cmp:
        raise ValueError("compliance.csv must have columns for image and compliance.")
    mp = {}
    for _, row in df.iterrows():
        base = Path(str(row[col_img])).name
        val  = str(row[col_cmp]).strip().lower()
        if val in {"1","true","yes","y","compliant"}:
            mp[base] = "compliant"
        elif val in {"0","false","no","n","noncompliant","non-compliant","non_compliant","bad"}:
            mp[base] = "noncompliant"
        else:
            # also infer from filename if it contains 'good'/'bad' etc.
            name_lower = base.lower()
            if ("noncompliant" in name_lower) or ("non-compliant" in name_lower) or ("bad" in name_lower):
                mp[base] = "noncompliant"
            elif ("title_compliant" in name_lower) or ("compliant" in name_lower) or ("good" in name_lower):
                mp[base] = "compliant"
            else:
                mp[base] = "unknown"
    return mp

def read_label_lines(p: Path) -> List[str]:
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]

def safe_symlink_or_copy(src: Path, dst: Path, mode: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        try:
            if dst.exists() or dst.is_symlink(): dst.unlink()
            os.symlink(src, dst)
        except Exception:
            shutil.copy2(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError("mode must be 'symlink' or 'copy'")

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def top_level_group(images_root: Path, image_path: Path) -> str:
    rel = rel_to(image_path, images_root)
    return rel.parts[0] if len(rel.parts) > 1 else "_root"

def parse_classes_file(path: Optional[Path]) -> Optional[Dict[int, str]]:
    if not path: return None
    if not path.exists(): return None
    names = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return {i:n for i,n in enumerate(names)}

# ------------- Stratified Group Split (approx) -------------
def evaluate_split(df: pd.DataFrame, test_idx: np.ndarray, stratum_col: str, target_rate: float) -> float:
    test_df = df.iloc[test_idx]
    total = df[stratum_col].value_counts().to_dict()
    testc = test_df[stratum_col].value_counts().to_dict()
    devs = []
    for s, tot in total.items():
        if tot == 0: continue
        rate = (testc.get(s, 0) / tot)
        devs.append(abs(rate - target_rate))
    return float(np.mean(devs)) if devs else 0.0

def best_group_split(df: pd.DataFrame, group_col: str, stratum_col: str, test_size: float,
                     tries: int = 100, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Repeat GroupShuffleSplit with different seeds and pick the one that best preserves stratum rates.
       Falls back to StratifiedShuffleSplit (or ShuffleSplit) if only one group exists."""
    if df[group_col].nunique() < 2:
        # No meaningful groups → do a (stratified) random split
        if df[stratum_col].nunique() > 1:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            rest_idx, test_idx = next(sss.split(df, df[stratum_col]))
        else:
            ss = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            rest_idx, test_idx = next(ss.split(df))
        return rest_idx, test_idx

    best_score, best_pair = 1e9, None
    rng = random.Random(seed)
    for _ in range(tries):
        rs = rng.randint(0, 10_000_000)
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=rs)
        rest_idx, test_idx = next(gss.split(df, groups=df[group_col]))
        score = evaluate_split(df, test_idx, stratum_col, target_rate=test_size)
        if score < best_score:
            best_score, best_pair = score, (rest_idx, test_idx)
    return best_pair

# ------------- Main -------------
def main():
    ap = argparse.ArgumentParser(description="Grouped + (approx) stratified splitter with label sanity checks.")
    ap.add_argument("--root", type=Path, default=Path("/workspace/Jugo/Dataset"))
    ap.add_argument("--images_subdir", type=str, default="images", help="Subfolder under ROOT with images; auto-fallback to ROOT if missing.")
    ap.add_argument("--labels_subdir", type=str, default="labels", help="Subfolder under ROOT with labels; created if missing.")
    ap.add_argument("--val", type=float, default=0.10)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--title_class_id", type=int, default=0, help="Class id considered PAGE_TITLE for 'has_title' strat.")
    ap.add_argument("--classes_file", type=Path, default=None, help="Optional file listing class names (one per line).")
    ap.add_argument("--compliance_csv", type=Path, default=None, help="Optional path to compliance.csv; if not set, tries ROOT/compliance.csv then /workspace/Jugo/compliance.csv.")
    ap.add_argument("--link_mode", choices=["symlink","copy"], default="symlink")
    ap.add_argument("--tries", type=int, default=200, help="Trials to search for a good stratified group split.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--create_empty_labels", action="store_true", help="Create empty label files when missing.")
    ap.add_argument("--fix_out_of_bounds", action="store_true", help="Clamp boxes to [0,1] and trim to image if needed.")
    args = ap.parse_args()

    ROOT = args.root

    # Resolve images dir
    IMAGES = ROOT / args.images_subdir
    if not IMAGES.exists():
        # Auto-fallback: if ROOT itself contains images, use ROOT
        has_root_images = any(p.is_file() and p.suffix.lower() in IMG_EXTS for p in ROOT.glob("*"))
        if has_root_images:
            print(f"[WARN] {IMAGES} not found; using ROOT as images dir.", file=sys.stderr)
            IMAGES = ROOT
        else:
            print(f"[ERR] Images dir not found and ROOT has no images: {IMAGES}", file=sys.stderr); sys.exit(1)

    # Resolve labels dir (create if missing)
    LABELS = ROOT / args.labels_subdir
    if not LABELS.exists():
        print(f"[WARN] {LABELS} not found; creating it (labels treated as missing).")
        LABELS.mkdir(parents=True, exist_ok=True)

    OUTS = {k: ROOT / k for k in ["train","val","test"]}
    for k, p in OUTS.items():
        (p / "images").mkdir(parents=True, exist_ok=True)
        (p / "labels").mkdir(parents=True, exist_ok=True)

    classes_map = parse_classes_file(args.classes_file)
    max_class_id = max(classes_map.keys()) if classes_map else None

    # Resolve compliance CSV
    comp_path = args.compliance_csv
    if comp_path is None:
        cand1 = ROOT / "compliance.csv"
        cand2 = Path("/workspace/Jugo/compliance.csv")
        comp_path = cand1 if cand1.exists() else (cand2 if cand2.exists() else None)
    comp_map = load_compliance_map(comp_path)

    # Scan images and labels
    issues = []  # rows for sanity_report.csv
    rows = []
    imgs = find_images(IMAGES)
    if not imgs:
        print("[ERR] No images found.", file=sys.stderr); sys.exit(1)

    for img_path in imgs:
        rel_img = rel_to(img_path, IMAGES)
        lab_path = label_for_image(LABELS, IMAGES, img_path)
        lab_exists = lab_path.exists()

        # derive group from top-level dir
        group = top_level_group(IMAGES, img_path)

        # read labels
        lines = read_label_lines(lab_path) if lab_exists else []
        has_title = False
        empty_file = (len(lines) == 0)

        if not lab_exists:
            issues.append({"image": str(rel_img), "label": str(rel_to(lab_path, LABELS)), "issue": "missing_label", "detail": "no label file"})
        elif empty_file:
            issues.append({"image": str(rel_img), "label": str(rel_to(lab_path, LABELS)), "issue": "empty_label", "detail": "label file has 0 lines"})

        cleaned_lines = []
        for li, ln in enumerate(lines):
            parts = ln.split()
            if len(parts) != 5:
                issues.append({"image": str(rel_img), "label": str(rel_to(lab_path, LABELS)), "issue": "malformed_line", "detail": f"line {li+1}: token count={len(parts)}"})
                continue
            try:
                cid = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
            except Exception:
                issues.append({"image": str(rel_img), "label": str(rel_to(lab_path, LABELS)), "issue": "parse_error", "detail": f"line {li+1}: cannot parse numbers"})
                continue

            # class id checks
            if cid < 0:
                issues.append({"image": str(rel_img), "label": str(rel_to(lab_path, LABELS)), "issue": "invalid_class_id", "detail": f"line {li+1}: cid={cid} < 0"})
                continue
            if max_class_id is not None and cid > max_class_id:
                issues.append({"image": str(rel_img), "label": str(rel_to(lab_path, LABELS)), "issue": "out_of_range_class_id", "detail": f"line {li+1}: cid={cid} > max_class={max_class_id}"})

            # bounds checks for normalized YOLO boxes
            ok_norm = 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1
            left, top, right, bottom = cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2
            ok_inside = (left >= 0 and top >= 0 and right <= 1 and bottom <= 1)

            if not ok_norm or not ok_inside:
                # optional clamp
                issues.append({"image": str(rel_img), "label": str(rel_to(lab_path, LABELS)), "issue": "out_of_bounds", "detail": f"line {li+1}: box outside [0,1] or crosses edge"})
                continue

            if cid == args.title_class_id:
                has_title = True

            cleaned_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        # compliance (by csv or unknown)
        cmp_key = img_path.name
        compliance = comp_map.get(cmp_key, "unknown")

        # if we are flat (_root) and have compliance, use it to define a more meaningful group
        # if group == "_root" and compliance in {"compliant","noncompliant"}:
        #     group = f"grp_{compliance}"

        # stratum logic
        if comp_map:
            stratum = f"{'T' if has_title else 'N'}|{compliance}"
        else:
            stratum = "T" if has_title else "N"

        rows.append({
            "image": str(img_path.resolve()),
            "label_src": str(lab_path.resolve()),
            "rel_image": str(rel_img),
            "group": group,
            "has_title": int(has_title),
            "compliance": compliance,
            "stratum": stratum,
            "cleaned_lines": cleaned_lines,
            "label_missing": (not lab_exists),
            "label_empty": empty_file
        })

    df = pd.DataFrame(rows)
    if df.empty:
        print("[ERR] No rows collected.", file=sys.stderr); sys.exit(1)

    # --------- Split: test vs rest (grouped + approx stratified) ---------
    test_size = args.test
    val_size = args.val
    if test_size + val_size >= 1.0:
        print("[ERR] val+test must be < 1.", file=sys.stderr); sys.exit(1)

    # test split
    rest_idx, test_idx = best_group_split(df, "group", "stratum", test_size, tries=args.tries, seed=args.seed)
    df_rest = df.iloc[rest_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    # train/val split on the rest
    rel_val = val_size / (1.0 - test_size)
    rest_idx2, val_idx2 = best_group_split(df_rest, "group", "stratum", rel_val, tries=args.tries, seed=args.seed+1)
    df_train = df_rest.iloc[rest_idx2].reset_index(drop=True)
    df_val   = df_rest.iloc[val_idx2].reset_index(drop=True)

    # --------- Materialize splits ---------
    def write_split(split_name: str, frame: pd.DataFrame):
        img_out_root = (args.root / split_name / "images")
        lab_out_root = (args.root / split_name / "labels")
        for _, r in frame.iterrows():
            img_src = Path(r["image"])
            rel_img = Path(r["rel_image"])
            lab_dst = lab_out_root / rel_img.with_suffix(".txt")
            img_dst = img_out_root / rel_img

            # image
            safe_symlink_or_copy(img_src, img_dst, args.link_mode)

            # label (always write cleaned copy)
            lab_dst.parent.mkdir(parents=True, exist_ok=True)
            cleaned = r["cleaned_lines"]
            if (not cleaned) and (r["label_missing"] or r["label_empty"]):
                # write empty file (so dataloader can open it)
                lab_dst.write_text("", encoding="utf-8")
            else:
                with open(lab_dst, "w", encoding="utf-8") as f:
                    for ln in cleaned:
                        f.write(ln + "\n")

    write_split("train", df_train)
    write_split("val",   df_val)
    write_split("test",  df_test)

    # --------- Reports ---------
    rep_path = ROOT / "sanity_report.csv"
    if issues:
        with open(rep_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image","label","issue","detail"])
            w.writeheader(); w.writerows(issues)
        print(f"[OK] Sanity report → {rep_path}  (rows={len(issues)})")
    else:
        print("[OK] No label issues found.")

    def counts(frame: pd.DataFrame):
        return {
            "images": int(len(frame)),
            "by_stratum": frame["stratum"].value_counts().to_dict(),
            "by_group":   frame["group"].value_counts().to_dict(),
            "has_title":  int(frame["has_title"].sum())
        }
    summary = {
        "train": counts(df_train),
        "val":   counts(df_val),
        "test":  counts(df_test),
        "total": counts(df)
    }
    sump = ROOT / "split_summary.json"
    sump.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Summary → {sump}")
    print("[DONE] Splits created at:", *(str((args.root / k)) for k in ["train","val","test"]), sep="\n  ")

if __name__ == "__main__":
    main()
