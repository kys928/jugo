#!/usr/bin/env python3
# merge_all_flat.py — Copy ALL charts (no filtering) into a single flat folder: /workspace/Jugo/Merged

from pathlib import Path
import shutil
import os

# Sources to include (add/remove as you wish)
SOURCES = [
    Path("/workspace/Jugo/good_charts"),
    Path("/workspace/Jugo/bad_charts"),
    Path("/workspace/Jugo/jugo_charts/good"),
    Path("/workspace/Jugo/jugo_charts/bad"),
]

# Output (flat)
OUT_DIR = Path("/workspace/Jugo/Merged")

# What we treat as "charts" (expand if you want)
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".svg"}  # (SVG is copied; it isn't raster)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def safe_copy(src: Path, dst_dir: Path, prefix: str):
    """Copy as <prefix>_<stem><ext>, ensure uniqueness by appending _n if needed."""
    ensure_dir(dst_dir)
    stem, ext = src.stem, src.suffix.lower()
    name = f"{prefix}_{stem}{ext}"
    out = dst_dir / name
    i = 1
    while out.exists():
        out = dst_dir / f"{prefix}_{stem}_{i}{ext}"
        i += 1
    shutil.copy2(src, out)
    return out

def main():
    ensure_dir(OUT_DIR)
    total = 0
    per_src = []
    for src_dir in SOURCES:
        if not src_dir.exists():
            print(f"[WARN] missing: {src_dir}")
            per_src.append((src_dir, 0))
            continue
        files = [p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
        count = len(files)
        print(f"[INFO] {src_dir} -> {count} file(s)")
        # prefix uses last two parts of the path for readability
        parts = [x for x in src_dir.as_posix().split("/") if x]
        prefix = "_".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
        for f in files:
            try:
                safe_copy(f, OUT_DIR, prefix)
            except Exception as e:
                print(f"[WARN] failed to copy {f}: {e}")
        total += count
        per_src.append((src_dir, count))
    print("\n=== merge_all_flat summary ===")
    for src_dir, count in per_src:
        print(f"{src_dir}: {count}")
    print(f"TOTAL merged: {total}")
    print(f"Output dir  : {OUT_DIR}")

if __name__ == "__main__":
    main()
