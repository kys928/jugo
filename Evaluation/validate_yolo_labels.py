#!/usr/bin/env python3
# label_with_ocr_titles.py — auto-label PAGE_TITLE (+ optional SUBTITLE) with PaddleOCR (GPU-ready, robust parsing)

import argparse, json, sys
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Iterable
import cv2, numpy as np
from paddleocr import PaddleOCR

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

def has_any_images(p: Path) -> bool:
    return any(x.is_file() and x.suffix.lower() in IMG_EXTS for x in p.rglob("*"))

def pick_images_dir(dataset_root: Path) -> Path:
    cand = dataset_root / "images"
    return cand if cand.exists() and has_any_images(cand) else dataset_root

def scan_images(images_dir: Path) -> List[Path]:
    return sorted([p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])

def rel_to(path: Path, base: Path) -> Path:
    return path.resolve().relative_to(base.resolve())

def polygon_to_xyxy(poly: Iterable[Iterable[float]]) -> Tuple[int,int,int,int]:
    pts = list(poly)
    xs = [float(pt[0]) for pt in pts]; ys = [float(pt[1]) for pt in pts]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))

def clamp(x, lo, hi): return max(lo, min(hi, x))

def to_yolo_line(cls_id: int, x1:int, y1:int, x2:int, y2:int, W:int, H:int) -> str:
    cx = ((x1 + x2) / 2) / W; cy = ((y1 + y2) / 2) / H
    w  = (x2 - x1) / W;      h  = (y2 - y1) / H
    cx = clamp(cx, 0.0, 1.0); cy = clamp(cy, 0.0, 1.0); w = clamp(w, 1e-6, 1.0); h = clamp(h, 1e-6, 1.0)
    L, T, R, B = cx - w/2, cy - h/2, cx + w/2, cy + h/2
    if L < 0: cx -= L
    if T < 0: cy -= T
    if R > 1: cx -= (R-1)
    if B > 1: cx -= (B-1)
    return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

def line_score(x1,y1,x2,y2,text,conf,W,H, max_y_pct:float) -> float:
    yc = (y1+y2)/2
    topness  = max(0.0, (H*max_y_pct - yc) / (H*max_y_pct))
    height_r = (y2-y1)/H; width_r = (x2-x1)/W
    length   = len(text or "")
    length_f = min(1.0, length/40.0)
    penalty  = (0.2 if length <= 2 else 0.0) + (0.2 if length >= 120 else 0.0)
    return float(0.45*topness + 0.25*height_r + 0.15*width_r + 0.10*length_f + 0.15*float(conf) - penalty)

def merge_lines_into_block(lines: List[Dict[str,Any]], gap_px:int) -> List[List[Dict[str,Any]]]:
    if not lines: return []
    ls = sorted(lines, key=lambda d: (d["y1"], d["x1"]))
    groups, cur = [], [ls[0]]
    for ln in ls[1:]:
        if ln["y1"] <= cur[-1]["y2"] + gap_px: cur.append(ln)
        else: groups.append(cur); cur = [ln]
    groups.append(cur); return groups

def bbox_of_group(group: List[Dict[str,Any]]) -> Tuple[int,int,int,int]:
    x1 = min(g["x1"] for g in group); y1 = min(g["y1"] for g in group)
    x2 = max(g["x2"] for g in group); y2 = max(g["y2"] for g in group)
    return x1,y1,x2,y2

def find_model_dir(root: Path, keyword: str) -> Optional[Path]:
    if not root.exists(): return None
    cands = []
    for p in root.iterdir():
        if p.is_dir() and keyword.lower() in p.name.lower():
            if (p/"inference.pdmodel").exists() and (p/"inference.pdiparams").exists():
                cands.append(p)
    cands.sort(key=lambda x: ("ppocr" not in x.name.lower(), x.name.lower()))
    return cands[0] if cands else None

def looks_like_paddlex_model_dir(d: Optional[Path]) -> bool:
    return bool(d and (d / "inference.yml").exists())

def extract_ocr_lines(ocr_result: Any) -> List[Tuple[List[List[float]], str, float]]:
    """Normalize OCR outputs (new `predict` dicts and legacy `ocr` tuples)."""
    out: List[Tuple[List[List[float]], str, float]] = []
    if ocr_result is None:
        return out

    # Try common new shape: {"data":[{points, transcription, score}, ...]}
    if isinstance(ocr_result, dict):
        seq = ocr_result.get("data") or ocr_result.get("pred") or ocr_result.get("result") or []
        for d in seq:
            poly = d.get("points") or d.get("polygon") or d.get("poly") or d.get("box")
            text = d.get("transcription") or d.get("text") or d.get("label") or ""
            conf = d.get("score") or d.get("confidence") or d.get("prob") or d.get("rec_score") or 0.0
            if poly is not None:
                out.append((poly, str(text), float(conf)))
        return out

    # Batch list
    batch = ocr_result[0] if isinstance(ocr_result, (list, tuple)) and len(ocr_result) == 1 else ocr_result

    # New predict: list of dicts
    if isinstance(batch, list) and batch and isinstance(batch[0], dict):
        for d in batch:
            poly = d.get("points") or d.get("polygon") or d.get("poly") or d.get("box")
            text = d.get("transcription") or d.get("text") or d.get("label") or ""
            conf = d.get("score") or d.get("confidence") or d.get("prob") or d.get("rec_score") or 0.0
            if poly is not None:
                out.append((poly, str(text), float(conf)))
        return out

    # Legacy: list of [poly, (text, score)]
    if isinstance(batch, list) and batch and isinstance(batch[0], (list, tuple)):
        for item in batch:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], (list, tuple)) and len(item[1]) >= 2:
                poly, meta = item[0], item[1]
                text, conf = meta[0], meta[1]
                out.append((poly, str(text), float(conf)))
            elif isinstance(item, dict):
                poly = item.get("points") or item.get("polygon")
                text = item.get("transcription") or item.get("text") or ""
                conf = item.get("score") or 0.0
                if poly is not None:
                    out.append((poly, str(text), float(conf)))
        return out

    # Fallback
    return out

def main():
    ap = argparse.ArgumentParser(description="Auto-label titles with PaddleOCR; write YOLO labels.")
    ap.add_argument("--dataset-root", type=Path, default=Path("/workspace/Jugo/Dataset"))
    ap.add_argument("--labels-root",  type=Path, default=Path("/workspace/Jugo/Dataset/labels"))
    ap.add_argument("--classes-out",  type=Path, default=Path("/workspace/Jugo/classes.txt"))
    ap.add_argument("--ocr-dir",      type=Path, default=Path("/workspace/Jugo/paddleocr_ppocrv3_en"),
                    help="Folder that may contain model subdirs (det/rec/cls). If not PaddleX-style, we fallback to managed models.")
    ap.add_argument("--device", default="cpu", help="Device string for PaddleOCR, e.g. 'cpu', 'gpu:0'.")
    ap.add_argument("--force-ocr-api", action="store_true",
                    help="Force legacy ocr() API (ignore predict()) if your wheel returns odd shapes.")
    ap.add_argument("--subtitle", action="store_true")
    ap.add_argument("--max-y-pct", type=float, default=0.38)
    ap.add_argument("--top-crop-pct", type=float, default=0.50)
    ap.add_argument("--min-height-px", type=int, default=14)
    ap.add_argument("--min-ocr-conf", type=float, default=0.50)
    ap.add_argument("--gap-px", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--debug-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ds_root = args.dataset_root
    if not ds_root.exists(): print(f"[ERR] dataset root not found: {ds_root}", file=sys.stderr); sys.exit(1)
    images_dir = pick_images_dir(ds_root)
    images = scan_images(images_dir)
    if args.limit > 0: images = images[:args.limit]
    if not images: print(f"[ERR] no images under: {images_dir}", file=sys.stderr); sys.exit(1)

    labels_root = args.labels_root; labels_root.mkdir(parents=True, exist_ok=True)
    classes_out = args.classes_out
    if not classes_out.exists():
        classes_out.parent.mkdir(parents=True, exist_ok=True)
        classes_out.write_text("PAGE_TITLE\nSUBTITLE\n", encoding="utf-8")
        print(f"[OK] Wrote classes.txt → {classes_out}")
    if args.debug_dir: args.debug_dir.mkdir(parents=True, exist_ok=True)

    det_dir = find_model_dir(args.ocr_dir, "det")
    rec_dir = find_model_dir(args.ocr_dir, "rec")
    cls_dir = find_model_dir(args.ocr_dir, "cls")

    use_local = looks_like_paddlex_model_dir(det_dir) and looks_like_paddlex_model_dir(rec_dir)
    if not use_local:
        print("[INFO] Local det/rec do not look like PaddleX models. Using managed models.")
        ocr = PaddleOCR(lang='en', ocr_version='PP-OCRv4', device=args.device)
    else:
        use_textline_orientation = bool(cls_dir and (cls_dir / "inference.yml").exists())
        print(f"[INFO] Using LOCAL OCR det={det_dir.name} rec={rec_dir.name} textline_orientation={use_textline_orientation}")
        try:
            ocr = PaddleOCR(
                text_detection_model_dir=str(det_dir),
                text_recognition_model_dir=str(rec_dir),
                textline_orientation_model_dir=(str(cls_dir) if use_textline_orientation else None),
                use_textline_orientation=use_textline_orientation,
                device=args.device,
            )
        except TypeError:
            ocr = PaddleOCR(
                det_model_dir=str(det_dir),
                rec_model_dir=str(rec_dir),
                cls_model_dir=(str(cls_dir) if use_textline_orientation else None),
                use_angle_cls=use_textline_orientation,
                use_gpu=args.device.startswith("gpu"),
            )

    use_predict = (not args.force-ocr-api) and hasattr(ocr, "predict")

    n_total = len(images)
    n_title = n_subtitle = n_empty = n_overwrote = n_skipped = 0

    for idx, img_path in enumerate(images, 1):
        rel = rel_to(img_path, images_dir)
        lab_path = (labels_root / rel).with_suffix(".txt")
        lab_path.parent.mkdir(parents=True, exist_ok=True)

        if lab_path.exists() and not args.overwrite:
            if lab_path.read_text(encoding="utf-8").strip():
                n_skipped += 1
                if idx % 100 == 0:
                    print(f"[{idx}/{n_total}] skipped(labeled)={n_skipped} titles={n_title} empty={n_empty}")
                continue

        im = cv2.imread(str(img_path))
        if im is None:
            lab_path.write_text("", encoding="utf-8"); n_empty += 1; continue
        H, W = im.shape[:2]

        roi = im
        if 0 < args.top_crop_pct < 1.0:
            y_cut = max(1, int(H * args.top_crop_pct))
            roi = im[0:y_cut, :, :]

        raw = ocr.predict(roi) if use_predict else ocr.ocr(roi)
        parsed = extract_ocr_lines(raw)

        # If nothing parsed for the first few images, print a hint once
        if idx <= 3 and not parsed:
            print(f"[WARN] No OCR lines parsed for: {img_path.name}. "
                  f"Try --force-ocr-api or relax thresholds (--max-y-pct 1 --top-crop-pct 1 --min-ocr-conf 0.1)")

        lines = []
        for poly, text, conf in parsed:
            try:
                x1,y1,x2,y2 = polygon_to_xyxy(poly)
            except Exception:
                continue
            if conf < args.min_ocr_conf: continue
            if (y2 - y1) < args.min_height_px: continue
            yc = (y1 + y2)/2
            if yc > args.max_y_pct * H: continue
            s = line_score(x1, y1, x2, y2, text, conf, W, H, args.max_y_pct)
            lines.append({"x1":x1,"y1":y1,"x2":x2,"y2":y2,"text":text,"conf":conf,"score":s})

        yolo_lines = []; title_box = None; subtitle_box = None
        if lines:
            groups = merge_lines_into_block(lines, gap_px=args.gap_px)
            def gscore(g):
                x1,y1,x2,y2 = bbox_of_group(g)
                return sum(ln["score"] for ln in g) + 0.15*((y2-y1)/H) + 0.10*((x2-x1)/W)
            groups = sorted(groups, key=lambda g: (-gscore(g), g[0]["y1"], g[0]["x1"]))
            t_x1, t_y1, t_x2, t_y2 = bbox_of_group(groups[0])
            t_x1 = int(max(0, min(W-1, t_x1))); t_y1 = int(max(0, min(H-1, t_y1)))
            t_x2 = int(max(t_x1+1, min(W, t_x2))); t_y2 = int(max(t_y1+1, min(H, t_y2)))
            title_box = (t_x1, t_y1, t_x2, t_y2)
            yolo_lines.append(to_yolo_line(0, t_x1, t_y1, t_x2, t_y2, W, H))
            n_title += 1

            if args.subtitle and len(groups) > 1:
                cand = None
                for g in groups[1:]:
                    x1,y1,x2,y2 = bbox_of_group(g)
                    if y1 >= t_y2 and (y1 - t_y2) <= int(0.08*H) and (y2 - y1) <= (t_y2 - t_y1)*1.05:
                        cand = (x1,y1,x2,y2); break
                if cand:
                    s_x1,s_y1,s_x2,s_y2 = cand
                    s_x1 = int(max(0, min(W-1, s_x1))); s_y1 = int(max(0, min(H-1, s_y1)))
                    s_x2 = int(max(s_x1+1, min(W, s_x2))); s_y2 = int(max(s_y1+1, min(H, s_y2)))
                    subtitle_box = (s_x1,s_y1,s_x2,s_y2)
                    yolo_lines.append(to_yolo_line(1, s_x1, s_y1, s_x2, s_y2, W, H))
                    n_subtitle += 1

        lab_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        if not yolo_lines: n_empty += 1

        if args.debug_dir:
            dbg = im.copy()
            if title_box:
                cv2.rectangle(dbg, (title_box[0],title_box[1]), (title_box[2],title_box[3]), (0,255,0), 2)
                cv2.putText(dbg, "TITLE", (title_box[0], max(0,title_box[1]-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            if subtitle_box:
                cv2.rectangle(dbg, (subtitle_box[0],subtitle_box[1]), (subtitle_box[2],subtitle_box[3]), (255,0,0), 2)
                cv2.putText(dbg, "SUBTITLE", (subtitle_box[0], max(0,subtitle_box[1]-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
            outp = (args.debug_dir / rel).with_suffix(".jpg")
            outp.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(outp), dbg)

        if idx % 100 == 0:
            print(f"[{idx}/{n_total}] titles={n_title} empty={n_empty} skipped={n_skipped}")

    report = {
        "total_images": n_total,
        "title_boxes": n_title,
        "subtitle_boxes": n_subtitle if args.subtitle else 0,
        "empty_label_files": n_empty,
        "skipped_existing_nonempty": n_skipped,
        "params": {
            "max_y_pct": args.max_y_pct,
            "top_crop_pct": args.top_crop_pct,
            "min_height_px": args.min_height_px,
            "min_ocr_conf": args.min_ocr_conf,
            "gap_px": args.gap_px,
            "subtitle": args.subtitle,
            "device": args.device,
            "api": "predict" if use_predict else "ocr()",
        }
    }
    (ds_root / "auto_label_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8"))
    print(json.dumps(report, indent=2))
    print(f"[OK] YOLO labels written under: {labels_root}")

if __name__ == "__main__":
    main()
