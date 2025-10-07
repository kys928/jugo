#!/usr/bin/env python3
"""
Fix and check YOLO labels for chart titles/subtitles.

- Repairs any boxes that extend outside the image by clamping/shrinking them.
- Backs up originals to /workspace/Jugo/Dataset/labels_backup_<timestamp>/
- Re-validates and prints a compact report.

Assumes:
  classes.txt lines:
    0: PAGE_TITLE
    1: SUBTITLE   (optional)
"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime
import json

ROOT = Path("/workspace/Jugo/Dataset")
LABELS_DIR = ROOT / "labels"
CLASSES_TXT = ROOT / "classes.txt"
EPS = 1e-8

def yolo_line_ok(cls:int, cx:float, cy:float, w:float, h:float) -> bool:
    if not (w > 0 and h > 0): return False
    if not (0 <= cx <= 1 and 0 <= cy <= 1): return False
    if not (w <= 1 and h <= 1): return False
    L = cx - w/2; R = cx + w/2
    T = cy - h/2; B = cy + h/2
    return (L >= -1e-6 and T >= -1e-6 and R <= 1+1e-6 and B <= 1+1e-6)

def clamp01(x:float) -> float:
    return 0.0 if x < 0 else (1.0 if x > 1 else x)

def repair_box(cx:float, cy:float, w:float, h:float) -> tuple[float,float,float,float]:
    # Basic range clamp
    cx = clamp01(cx); cy = clamp01(cy)
    w = max(min(w, 1.0), 1e-6)
    h = max(min(h, 1.0), 1e-6)

    # Shrink width/height so box fits inside image given the center
    max_w = max(2*min(cx, 1-cx), 0.0)
    max_h = max(2*min(cy, 1-cy), 0.0)
    if max_w < 1e-6: w = 1e-6
    else:            w = min(w, max_w - EPS if max_w > EPS else max_w)

    if max_h < 1e-6: h = 1e-6
    else:            h = min(h, max_h - EPS if max_h > EPS else max_h)

    # Final numeric clamp
    w = max(min(w, 1.0), 1e-6)
    h = max(min(h, 1.0), 1e-6)
    return cx, cy, w, h

def parse_line(line:str):
    parts = line.strip().split()
    if len(parts) != 5: return None
    try:
        cls = int(parts[0])
        cx, cy, w, h = map(float, parts[1:])
        return cls, cx, cy, w, h
    except Exception:
        return None

def load_classes_ok() -> bool:
    if not CLASSES_TXT.exists(): return False
    lines = [ln.strip() for ln in CLASSES_TXT.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return len(lines) >= 1 and lines[0].upper() == "PAGE_TITLE"

def main():
    if not LABELS_DIR.exists():
        print(f"[ERR] Labels dir not found: {LABELS_DIR}")
        return

    # Prepare backup folder
    backup_dir = ROOT / f"labels_backup_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    backup_made = False

    # Stats
    images_scanned = 0
    labels_present = 0
    missing = 0
    empty = 0
    titled_valid = 0
    with_subtitle = 0
    malformed_files = 0

    unlabeled_no_title = []
    malformed_reasons = {"bbox_outside_image": []}
    fixed_files = []
    still_malformed = []

    # Walk labels (assume one label per image path mirror)
    all_labels = sorted(LABELS_DIR.rglob("*.txt"))
    images_scanned = len(all_labels)
    for lab in all_labels:
        labels_present += 1
        raw = lab.read_text(encoding="utf-8")
        lines = [ln for ln in raw.splitlines() if ln.strip()]

        if not lines:
            empty += 1
            unlabeled_no_title.append(lab.name)
            continue

        had_malformed = False
        repaired_any = False
        parsed_lines = []
        for ln in lines:
            rec = parse_line(ln)
            if rec is None:
                had_malformed = True
                # keep the raw line; we can’t fix unknown format
                parsed_lines.append(ln)
                continue
            cls, cx, cy, w, h = rec
            if not yolo_line_ok(cls, cx, cy, w, h):
                # try to repair YOLO box
                cx2, cy2, w2, h2 = repair_box(cx, cy, w, h)
                if yolo_line_ok(cls, cx2, cy2, w2, h2):
                    ln = f"{cls} {cx2:.6f} {cy2:.6f} {w2:.6f} {h2:.6f}"
                    repaired_any = True
                else:
                    had_malformed = True
                    malformed_reasons["bbox_outside_image"].append(f"{lab.name}: {cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            parsed_lines.append(ln)

        # If we changed anything, back up & write
        new_text = "\n".join(parsed_lines) + ("\n" if parsed_lines else "")
        if new_text != raw:
            if not backup_made:
                backup_dir.mkdir(parents=True, exist_ok=True)
                backup_made = True
            # mirror path inside backup dir
            rel = lab.relative_to(LABELS_DIR)
            (backup_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (backup_dir / rel).write_text(raw, encoding="utf-8")
            lab.write_text(new_text, encoding="utf-8")
            fixed_files.append(lab.name)

        # Re-validate after potential fix
        lines2 = [ln for ln in new_text.splitlines() if ln.strip()]
        has_title = False
        has_sub = False
        still_bad = False
        for ln in lines2:
            rec = parse_line(ln)
            if rec is None:
                still_bad = True
                continue
            cls, cx, cy, w, h = rec
            ok = yolo_line_ok(cls, cx, cy, w, h)
            if not ok:
                still_bad = True
            if ok and cls == 0:
                has_title = True
            if ok and cls == 1:
                has_sub = True

        if still_bad:
            malformed_files += 1
            still_malformed.append(lab.name)

        if has_title:
            titled_valid += 1
        else:
            unlabeled_no_title.append(lab.name)

        if has_sub:
            with_subtitle += 1

    report = {
        "images_scanned": images_scanned,
        "labels_present": labels_present,
        "missing": missing,
        "empty_label_files": empty,
        "titled_valid": titled_valid,
        "with_subtitle": with_subtitle,
        "malformed_label_files": malformed_files,
        "fixed_files": sorted(fixed_files),
        "still_malformed": sorted(still_malformed),
        "classes_txt_ok": load_classes_ok(),
        "malformed_reasons_samples": {
            k: v[:10] for k, v in malformed_reasons.items() if v
        }
    }

    print("\n=== Fix & Integrity Report ===")
    print(f"Images scanned:        {images_scanned}")
    print(f"Labels present:        {labels_present}  (missing: {missing})")
    print(f"TITLED (valid cls 0):  {titled_valid}")
    print(f"With SUBTITLE (cls 1): {with_subtitle}")
    print(f"Malformed label files: {malformed_files}")
    print(f"Auto-fixed files:      {len(fixed_files)}{' (backed up)' if fixed_files else ''}")
    print(f"classes.txt ok:        {report['classes_txt_ok']}")
    if report["malformed_reasons_samples"]:
        print("\nMalformed reasons (samples):")
        for k, arr in report["malformed_reasons_samples"].items():
            print(f"  {k}: {len(arr)} sample(s)")
            for s in arr:
                print(f"    - {s}")

    out_json = ROOT / "label_fix_and_integrity_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON → {out_json}")
    if fixed_files:
        print("Backup of originals →", backup_dir)

if __name__ == "__main__":
    main()
