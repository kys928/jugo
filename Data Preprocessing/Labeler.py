#!/usr/bin/env python3
"""
create_labels_scaffold_yolo.py

Creates a YOLO labels tree under /workspace/Jugo/Dataset/labels (no symlink),
and writes /workspace/Jugo/classes.txt with:
  PAGE_TITLE
  SUBTITLE

- Images are searched under /workspace/Jugo/Dataset/images if it exists and has images;
  otherwise directly under /workspace/Jugo/Dataset.
- For each image, creates a matching empty .txt label if missing.
- Existing label files are left untouched unless --overwrite is passed.

Usage (defaults):
  python create_labels_scaffold_yolo.py

Options:
  --overwrite            Overwrite existing label files with empty content.
  --dataset-root PATH    Default: /workspace/Jugo/Dataset
  --classes-out  PATH    Default: /workspace/Jugo/classes.txt
"""

import argparse
from pathlib import Path
import sys

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

def has_any_images(p: Path) -> bool:
    return any(x.is_file() and x.suffix.lower() in IMG_EXTS for x in p.rglob("*"))

def pick_images_dir(dataset_root: Path) -> Path:
    cand = dataset_root / "images"
    if cand.exists() and has_any_images(cand):
        return cand
    return dataset_root

def scan_images(images_dir: Path):
    return sorted([p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])

def rel_to(path: Path, base: Path) -> Path:
    return path.resolve().relative_to(base.resolve())

def main():
    ap = argparse.ArgumentParser(description="Create YOLO labels scaffold and classes.txt (no symlink).")
    ap.add_argument("--dataset-root", type=Path, default=Path("/workspace/Jugo/Dataset"))
    ap.add_argument("--classes-out", type=Path, default=Path("/workspace/Jugo/classes.txt"))
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing label files with empty content.")
    args = ap.parse_args()

    ds_root = args.dataset_root
    if not ds_root.exists():
        print(f"[ERR] Dataset root not found: {ds_root}", file=sys.stderr)
        sys.exit(1)

    images_dir = pick_images_dir(ds_root)
    imgs = scan_images(images_dir)
    if not imgs:
        print(f"[ERR] No images found under: {images_dir}", file=sys.stderr)
        sys.exit(1)

    labels_root = ds_root / "labels"
    labels_root.mkdir(parents=True, exist_ok=True)

    # Write classes.txt (PAGE_TITLE, SUBTITLE)
    classes_out = args.classes_out
    classes_out.parent.mkdir(parents=True, exist_ok=True)
    if not classes_out.exists():
        classes_out.write_text("PAGE_TITLE\nSUBTITLE\n", encoding="utf-8")
        print(f"[OK] Wrote classes.txt → {classes_out}")
    else:
        print(f"[OK] classes.txt exists → {classes_out} (left unchanged)")

    # Create empty label files mirroring images
    made, skipped, overwritten = 0, 0, 0
    for img in imgs:
        rel = rel_to(img, images_dir)                 # e.g., sub/foo.png or foo.png
        lab_path = (labels_root / rel).with_suffix(".txt")
        lab_path.parent.mkdir(parents=True, exist_ok=True)
        if lab_path.exists():
            if args.overwrite:
                lab_path.write_text("", encoding="utf-8")
                overwritten += 1
            else:
                skipped += 1
        else:
            lab_path.write_text("", encoding="utf-8")
            made += 1

    print(f"[OK] Labels folder: {labels_root}")
    print(f"  New empty labels: {made}")
    print(f"  Existing kept:    {skipped}")
    if args.overwrite:
        print(f"  Overwritten:      {overwritten}")

    print("\nNext steps:")
    print("  • Use a tool (e.g., LabelImg) to DRAW boxes for images that DO have titles.")
    print("    Leave the file empty ONLY for images with NO title (valid negatives).")
    print(f"    labelImg {images_dir} {labels_root}   # YOLO format; load classes.txt at {classes_out}")

if __name__ == "__main__":
    main()
