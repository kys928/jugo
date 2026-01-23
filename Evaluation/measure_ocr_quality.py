#!/usr/bin/env python3
# measure_ocr_quality.py — evaluates OCR vs. GT with normalization (Option A)

from __future__ import annotations
from pathlib import Path
import csv, json, re, unicodedata
from typing import Dict, List, Tuple

# --------- Config (paths) ----------
GT_CSV      = Path("/workspace/Jugo/gt/gt_titles_200.csv")
PRED_JSON   = Path("/workspace/Jugo/out/ocr_results.json")
OUT_ERRORS  = Path("/workspace/Jugo/out/ocr_eval_errors.csv")

# --------- Normalization rules ----------
# Add/remove patterns here to ignore decorative tokens in BOTH GT and OCR
DECORATION_PATTERNS = [
    r"\*+\s*wow\s*\*+",            # *WOW*, **WOW**
    r"\bwow\b",                    # wow
    r"\brainbow!?\b",              # rainbow or rainbow!
    r"[•◦●○◆◇■□▮▯▸▹►]+",          # bullet-like glyphs
]

def normalize_text(s: str) -> str:
    """Unicode-normalize, unify punctuation, drop decoration, squeeze spaces."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)

    # unify punctuation that commonly differs
    s = (s.replace("–", "-").replace("—", "-")
           .replace("“", '"').replace("”", '"')
           .replace("’", "'").replace("`", "'"))

    # remove decoration patterns
    if DECORATION_PATTERNS:
        s = re.sub("|".join(DECORATION_PATTERNS), " ", s, flags=re.IGNORECASE)

    # collapse whitespace and trim
    s = re.sub(r"\s+", " ", s).strip()
    return s

# --------- CER (Levenshtein) ----------
def levenshtein(a: str, b: str) -> int:
    """Classic O(len(a)*len(b)) DP edit distance."""
    la, lb = len(a), len(b)
    if la == 0: return lb
    if lb == 0: return la
    # Use two rows to save memory
    prev = list(range(lb + 1))
    curr = [0] * (lb + 1)
    for i in range(1, la + 1):
        curr[0] = i
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost # substitution
            )
        prev, curr = curr, prev
    return prev[lb]

def cer(gt: str, pred: str) -> float:
    gt, pred = normalize_text(gt), normalize_text(pred)
    if len(gt) == 0:
        # define CER for empty GT: if pred also empty -> 0, else 100%
        return 0.0 if len(pred) == 0 else 100.0
    dist = levenshtein(gt, pred)
    return 100.0 * (dist / len(gt))

# --------- Field recall ----------
# We consider a field "found" if the normalized GT token is a substring
# of the normalized OCR title (case-insensitive).
FIELD_COLUMNS = ["who_gt", "what_gt", "unit_gt", "when_gt", "scenario_gt"]

def contains_token(hay: str, needle: str) -> bool:
    hay = normalize_text(hay).lower()
    needle = normalize_text(needle).lower()
    if not needle:
        return False
    return needle in hay

# --------- I/O helpers ----------
def read_gt_rows(path: Path) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        rows = list(rdr)
    if not rows or "image_path" not in rows[0]:
        raise SystemExit("[ERR] GT CSV must have an 'image_path' column.")
    return rows

def read_preds(path: Path) -> Dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    preds = {}
    for rec in data:
        img = rec.get("image_path") or rec.get("path") or ""
        title = ((rec.get("title") or {}).get("ocr_text")) or rec.get("title_text") or ""
        subtitle = ((rec.get("subtitle") or {}).get("ocr_text")) or rec.get("subtitle_text") or ""
        preds[img] = {"title": title, "subtitle": subtitle}
    return preds

def by_basename_map(preds: Dict[str, dict]) -> Dict[str, dict]:
    m = {}
    for k, v in preds.items():
        base = Path(k).name.lower()
        m[base] = v
    return m

# --------- Main evaluation ----------
def main():
    if not GT_CSV.exists():
        raise SystemExit(f"[ERR] GT CSV not found: {GT_CSV}")
    if not PRED_JSON.exists():
        raise SystemExit(f"[ERR] Predictions JSON not found: {PRED_JSON}")

    gt_rows = read_gt_rows(GT_CSV)
    preds = read_preds(PRED_JSON)
    preds_by_base = by_basename_map(preds)

    # Accumulators
    title_cers: List[float] = []
    subtitle_cers: List[float] = []

    field_found = {k: 0 for k in FIELD_COLUMNS}
    field_total = {k: 0 for k in FIELD_COLUMNS}

    error_rows: List[dict] = []

    for r in gt_rows:
        pth = r.get("image_path", "")
        base = Path(pth).name.lower()

        pred = preds.get(pth)
        if pred is None:
            # try basename fallback
            pred = preds_by_base.get(base)

        # pull texts
        gt_title  = r.get("title_gt", "") or ""
        gt_sub    = r.get("subtitle_gt", "") or ""

        pred_title = (pred or {}).get("title", "") or ""
        pred_sub   = (pred or {}).get("subtitle", "") or ""

        # CERs (score only when GT is non-empty)
        if gt_title.strip():
            c = cer(gt_title, pred_title)
            title_cers.append(c)
        if gt_sub.strip():
            c = cer(gt_sub, pred_sub)
            subtitle_cers.append(c)

        # Field recall (only count rows where GT field is present)
        ocr_join = pred_title  # titles-only evaluation
        for fld in FIELD_COLUMNS:
            gt_tok = r.get(fld, "") or ""
            if gt_tok.strip():
                field_total[fld] += 1
                if contains_token(ocr_join, gt_tok):
                    field_found[fld] += 1

        # Collect error cases for inspection (always write a row)
        row_out = {
            "image_path": pth,
            "gt_title_norm": normalize_text(gt_title),
            "ocr_title_norm": normalize_text(pred_title),
            "title_cer": cer(gt_title, pred_title) if gt_title.strip() else "",
            "gt_subtitle_norm": normalize_text(gt_sub),
            "ocr_subtitle_norm": normalize_text(pred_sub),
            "subtitle_cer": cer(gt_sub, pred_sub) if gt_sub.strip() else "",
        }
        for fld in FIELD_COLUMNS:
            gt_tok = r.get(fld, "") or ""
            row_out[fld] = normalize_text(gt_tok)
            if gt_tok.strip():
                row_out[f"{fld.replace('_gt','')}_found"] = 1 if contains_token(ocr_join, gt_tok) else 0
            else:
                row_out[f"{fld.replace('_gt','')}_found"] = ""
        error_rows.append(row_out)

    # Aggregate stats
    def avg(xs: List[float]) -> float:
        return sum(xs) / max(1, len(xs))

    title_cer_avg = avg(title_cers)
    subtitle_cer_avg = avg(subtitle_cers)

    # Print report
    print("=== OCR Quality ===")
    print(f"Title CER:    {title_cer_avg:.3f}%")
    print(f"Subtitle CER: {subtitle_cer_avg:.3f}%")

    print("=== Field Recall ===")
    for fld in FIELD_COLUMNS:
        found, total = field_found[fld], field_total[fld]
        pct = 100.0 * (found / total) if total > 0 else 0.0
        label = fld.replace("_gt", "").capitalize().ljust(8)
        print(f"{label}: {pct:6.3f}%  (found {found}/{total})")

    # Write error cases CSV
    OUT_ERRORS.parent.mkdir(parents=True, exist_ok=True)
    cols = list(error_rows[0].keys()) if error_rows else []
    with open(OUT_ERRORS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(error_rows)
    print(f"Saved error cases → {OUT_ERRORS}")

if __name__ == "__main__":
    main()
