#!/usr/bin/env python3
# make_ocr_json_paddle_local.py — PaddleOCR PP-OCRv3 (local), robust CSV + optional GPU

from pathlib import Path
import csv, json, sys, argparse, time

# ------- Defaults (override via CLI) -------
DEFAULT_CSV_CANDIDATES = [
    Path("/workspace/Jugo/gt/combined_dataset.csv"),
    Path("/mnt/data/combined_dataset.csv"),
]
DEFAULT_OUT_JSON = Path("/workspace/Jugo/out/ocr_results.json")

DEFAULT_DET_DIR = Path("/workspace/Jugo/paddleocr_ppocrv3_en/en_PP-OCRv3_det_infer")
DEFAULT_REC_DIR = Path("/workspace/Jugo/paddleocr_ppocrv3_en/en_PP-OCRv3_rec_infer")
DEFAULT_CLS_DIR = None  # set to a dir if you actually have a cls model; else keep None

# ------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Run PaddleOCR over held-out CSV and write ocr_results.json")
    ap.add_argument("--csv", type=Path, default=None,
                    help="Path to combined_dataset.csv (if omitted, tries sensible defaults).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON,
                    help="Output JSON path (default: /workspace/Jugo/out/ocr_results.json).")
    ap.add_argument("--det-dir", type=Path, default=DEFAULT_DET_DIR, help="PP-OCRv3 det model dir")
    ap.add_argument("--rec-dir", type=Path, default=DEFAULT_REC_DIR, help="PP-OCRv3 rec model dir")
    ap.add_argument("--cls-dir", type=Path, default=DEFAULT_CLS_DIR, help="PP-OCR cls model dir (optional)")
    ap.add_argument("--use-gpu", action="store_true", help="Use GPU (requires paddlepaddle-gpu installed)")
    ap.add_argument("--max-pages", type=int, default=None, help="Process at most N rows (debug)")
    return ap.parse_args()

def pick_csv_path(arg_csv: Path | None) -> Path:
    if arg_csv:
        return arg_csv
    for p in DEFAULT_CSV_CANDIDATES:
        if p.exists():
            return p
    sys.exit("[ERR] Could not find combined_dataset.csv. Pass --csv /path/to/combined_dataset.csv")

def check_dir(d: Path, name: str):
    if not d or not d.exists():
        print(f"[ERR] Missing {name}: {d}"); sys.exit(1)
    has_model = any(p.suffix==".pdmodel" for p in d.rglob("*"))
    has_params = any(p.suffix==".pdiparams" for p in d.rglob("*"))
    if not (has_model and has_params):
        print(f"[ERR] {name} is not an exported Paddle Inference model dir: {d}"); sys.exit(1)

def init_engine(det_dir: Path, rec_dir: Path, cls_dir: Path | None, use_gpu: bool):
    try:
        from paddleocr import PaddleOCR
    except Exception as e:
        print("[ERR] Cannot import PaddleOCR (pip install paddleocr):", e); sys.exit(1)

    check_dir(det_dir, "det_model_dir"); check_dir(rec_dir, "rec_model_dir")
    if cls_dir:
        check_dir(cls_dir, "cls_model_dir")

    ocr = PaddleOCR(
        use_angle_cls=bool(cls_dir),
        lang="en",
        ocr_version="PP-OCRv3",
        use_gpu=use_gpu,
        det_model_dir=str(det_dir),
        rec_model_dir=str(rec_dir),
        cls_model_dir=(str(cls_dir) if cls_dir else None),
        show_log=False
    )
    return ocr

def ocr_join_and_stats(ocr, img_path: str, use_cls: bool) -> tuple[str, float, int]:
    """Returns (joined_text, avg_conf, n_lines)."""
    res = ocr.ocr(img_path, cls=use_cls)
    texts, confs = [], []
    for page in res or []:
        for (_box, (txt, conf)) in page or []:
            txt = (txt or "").strip()
            if txt:
                texts.append(txt)
                try:
                    confs.append(float(conf))
                except Exception:
                    pass
    joined = " ".join(texts).strip()
    avg_conf = (sum(confs) / len(confs)) if confs else 0.0
    return joined, avg_conf, len(texts)

def main():
    args = parse_args()
    csv_path = pick_csv_path(args.csv)

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "image_path" not in rows[0]:
        sys.exit("[ERR] CSV must have an 'image_path' column.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ocr = init_engine(args.det_dir, args.rec_dir, args.cls_dir, args.use_gpu)

    preds = []
    t0 = time.time()
    total = len(rows) if args.max_pages is None else min(args.max_pages, len(rows))
    for i, row in enumerate(rows[:total], 1):
        p = row["image_path"]
        try:
            text, avg_conf, n_lines = ocr_join_and_stats(ocr, p, use_cls=bool(args.cls_dir))
        except Exception as e:
            print(f"[WARN] OCR failed on {p}: {e}")
            text, avg_conf, n_lines = "", 0.0, 0

        # We don't split title/subtitle here (no crops), keep subtitle empty
        preds.append({
            "image_path": p,
            "engine": "PaddleOCR PP-OCRv3 (local)",
            "title": {"ocr_text": text, "avg_conf": avg_conf, "n_lines": n_lines},
            "subtitle": {"ocr_text": "", "avg_conf": 0.0, "n_lines": 0}
        })

        if i % 25 == 0:
            print(f"[INFO] OCR {i}/{total}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Wrote {len(preds)} predictions → {args.out}")
    print(f"[INFO] Elapsed: {time.time() - t0:.1f}s")
    print("Next: python measure_ocr_quality.py --gt", csv_path, "--pred", args.out)

if __name__ == "__main__":
    main()
