#!/usr/bin/env python3
# make_ocr_json_paddle_v27.py — PaddleOCR 2.7 (no PaddleX), local PP-OCRv3 models

from pathlib import Path
import csv, json, sys

GT_IN    = Path("/workspace/Jugo/gt/combined_dataset_paths_fixed.csv")
GT_EVAL  = Path("/workspace/Jugo/gt/gt_titles_200.csv")
OUT_JSON = Path("/workspace/Jugo/out/ocr_results.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

# point to your local PP-OCRv3 exported inference dirs
DET_DIR = Path("/workspace/Jugo/paddleocr_ppocrv3_en/en_PP-OCRv3_det_infer")
REC_DIR = Path("/workspace/Jugo/paddleocr_ppocrv3_en/en_PP-OCRv3_rec_infer")
CLS_DIR = None  # set to a dir if you actually have a cls model; else keep None

def check_dir(d: Path, name: str):
    if not d or not d.exists():
        print(f"[ERR] Missing {name}: {d}"); sys.exit(1)
    if not any(p.suffix==".pdmodel" for p in d.rglob("*")) or not any(p.suffix==".pdiparams" for p in d.rglob("*")):
        print(f"[ERR] {name} is not an exported Paddle Inference model dir: {d}"); sys.exit(1)

def init_engine():
    try:
        from paddleocr import PaddleOCR
    except Exception as e:
        print("[ERR] Cannot import PaddleOCR 2.7:", e); sys.exit(1)
    check_dir(DET_DIR, "det_model_dir"); check_dir(REC_DIR, "rec_model_dir")

    ocr = PaddleOCR(
        use_angle_cls=bool(CLS_DIR),      # False if no cls model
        lang="en",
        ocr_version="PP-OCRv3",
        use_gpu=False,                    # set True only if you installed paddlepaddle-gpu
        det_model_dir=str(DET_DIR),
        rec_model_dir=str(REC_DIR),
        cls_model_dir=(str(CLS_DIR) if CLS_DIR else None),
        show_log=False
    )
    return ocr

def ocr_text(ocr, img_path: str) -> str:
    res = ocr.ocr(img_path, cls=bool(CLS_DIR))
    lines = []
    for page in res or []:
        for (_box, (txt, _conf)) in page or []:
            if txt: lines.append(txt.strip())
    return " ".join(lines).strip()

def main():
    if not GT_IN.exists():
        print(f"[ERR] GT CSV not found: {GT_IN}"); sys.exit(1)

    GT_EVAL.parent.mkdir(parents=True, exist_ok=True)
    GT_EVAL.write_text(GT_IN.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[INFO] Copied GT → {GT_EVAL}")

    with open(GT_IN, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "image_path" not in rows[0]:
        print("[ERR] CSV must have an 'image_path' column."); sys.exit(1)

    ocr = init_engine()

    preds = []
    for i, row in enumerate(rows, 1):
        p = row["image_path"]
        try: text = ocr_text(ocr, p)
        except Exception as e:
            print(f"[WARN] OCR failed on {p}: {e}"); text = ""
        preds.append({"image_path": p, "title": {"ocr_text": text}, "subtitle": {"ocr_text": ""}})
        if i % 25 == 0: print(f"[INFO] OCR {i}/{len(rows)}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Wrote {len(preds)} predictions → {OUT_JSON}")
    print("Next: python /mnt/data/measure_ocr_quality.py")

if __name__ == "__main__":
    main()
