#!/usr/bin/env python3
# label_with_ocr_titles.py — no-arg, GPU-aware; prints FOUND/NO TITLE and writes YOLO labels

import json, sys, types
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Iterable

# ---- NumPy polyfills so older deps work on NumPy>=2 ----
import numpy as np
if not hasattr(np, "int"):   np.int   = int    # noqa
if not hasattr(np, "float"): np.float = float  # noqa
if not hasattr(np, "bool"):  np.bool  = np.bool_  # noqa
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "float":   [np.float16, np.float32, np.float64],
        "int":     [np.int8, np.int16, np.int32, np.int64],
        "uint":    [np.uint8, np.uint16, np.uint32, np.uint64],
        "complex": [np.complex64, np.complex128],
        "others":  [np.bool_, np.object_, np.str_, np.bytes_],
    }

import cv2
from paddleocr import PaddleOCR

# ---- Paddle shim: make paddle.fluid.core.* available for old PaddleOCR utility ----
try:
    import paddle
except Exception as e:
    paddle = None
    print(f"[WARN] paddle import failed ({e}); CPU only.", file=sys.stderr)

if paddle is not None:
    if not hasattr(paddle, "fluid"):
        paddle.fluid = types.SimpleNamespace()
    if not hasattr(paddle.fluid, "core"):
        class _CoreShim:
            @staticmethod
            def is_compiled_with_rocm(): return False
            @staticmethod
            def is_compiled_with_cuda():
                try:
                    return bool(paddle.is_compiled_with_cuda())
                except Exception:
                    return False
        paddle.fluid.core = _CoreShim()

# -------------------- config --------------------
DATASET_ROOT = Path("/workspace/Jugo/Dataset")
LABELS_ROOT  = DATASET_ROOT / "labels"
CLASSES_OUT  = Path("/workspace/Jugo/classes.txt")
OCR_DIR      = Path("/workspace/Jugo/paddleocr_ppocrv3_en")  # if empty, PaddleOCR will auto-download

SUBTITLE      = True
MAX_Y_PCT     = 0.60
TOP_CROP_PCT  = 0.60
MIN_HEIGHT_PX = 14
MIN_OCR_CONF  = 0.30
GAP_PX        = 16
OVERWRITE     = False
DEBUG_DIR: Optional[Path] = None

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# -------------------- helpers --------------------
def has_any_images(p: Path) -> bool:
    return any(x.is_file() and x.suffix.lower() in IMG_EXTS for x in p.rglob("*"))

def pick_images_dir(dataset_root: Path) -> Path:
    cand = dataset_root / "images"
    return cand if cand.exists() and has_any_images(cand) else dataset_root

def scan_images(images_dir: Path) -> List[Path]:
    return sorted(
        p for p in images_dir.rglob("*")
        if p.suffix.lower() in IMG_EXTS and "-checkpoint" not in p.name
    )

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

def extract_ocr_lines(ocr_result: Any) -> List[Tuple[List[List[float]], str, float]]:
    out: List[Tuple[List[List[float]], str, float]] = []
    if ocr_result is None: return out
    batch = ocr_result[0] if isinstance(ocr_result, (list, tuple)) and len(ocr_result) == 1 else ocr_result

    if isinstance(batch, list) and batch and isinstance(batch[0], dict):
        for d in batch:
            poly = d.get("points") or d.get("polygon") or d.get("poly") or d.get("box")
            text = d.get("transcription") or d.get("text") or d.get("label") or ""
            conf = d.get("score") or d.get("confidence") or d.get("prob") or d.get("rec_score") or 0.0
            if poly is not None:
                out.append((poly, str(text), float(conf)))
        return out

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

    if isinstance(ocr_result, list) and len(ocr_result) == 1 and isinstance(ocr_result[0], list) and ocr_result[0] and isinstance(ocr_result[0][0], dict):
        for d in ocr_result[0]:
            poly = d.get("points") or d.get("polygon")
            text = d.get("transcription") or d.get("text") or ""
            conf = d.get("score") or 0.0
            if poly is not None:
                out.append((poly, str(text), float(conf)))
        return out

    return out

def build_ocr(det_dir: Optional[Path], rec_dir: Optional[Path], cls_dir: Optional[Path], device_str: str):
    def has_legacy(p: Optional[Path]) -> bool:
        return bool(p) and (p/"inference.pdmodel").exists() and (p/"inference.pdiparams").exists()

    if has_legacy(det_dir) and has_legacy(rec_dir):
        try:
            return PaddleOCR(
                text_detection_model_dir=str(det_dir),
                text_recognition_model_dir=str(rec_dir),
                textline_orientation_model_dir=(str(cls_dir) if has_legacy(cls_dir) else None),
                use_textline_orientation=False,
                device=device_str,
                lang='en'
            )
        except TypeError:
            return PaddleOCR(
                det_model_dir=str(det_dir),
                rec_model_dir=str(rec_dir),
                cls_model_dir=(str(cls_dir) if has_legacy(cls_dir) else None),
                use_angle_cls=False,
                use_gpu=device_str.startswith("gpu"),
                lang='en'
            )
    try:
        return PaddleOCR(lang='en', ocr_version='PP-OCRv4', device=device_str)
    except TypeError:
        return PaddleOCR(lang='en', ocr_version='PP-OCRv4', use_gpu=device_str.startswith("gpu"))

def main():
    if not DATASET_ROOT.exists():
        print(f"[ERR] dataset root not found: {DATASET_ROOT}", file=sys.stderr); sys.exit(1)

    images_dir = pick_images_dir(DATASET_ROOT)
    images = scan_images(images_dir)
    if not images:
        print(f"[ERR] no images under: {images_dir}", file=sys.stderr); sys.exit(1)

    LABELS_ROOT.mkdir(parents=True, exist_ok=True)
    if not CLASSES_OUT.exists():
        CLASSES_OUT.parent.mkdir(parents=True, exist_ok=True)
        CLASSES_OUT.write_text("PAGE_TITLE\nSUBTITLE\n", encoding="utf-8")
        print(f"[OK] Wrote classes.txt → {CLASSES_OUT}")

    det_dir = next((p for p in OCR_DIR.iterdir() if p.is_dir() and "det" in p.name.lower()), None) if OCR_DIR.exists() else None
    rec_dir = next((p for p in OCR_DIR.iterdir() if p.is_dir() and "rec" in p.name.lower()), None) if OCR_DIR.exists() else None
    cls_dir = next((p for p in OCR_DIR.iterdir() if p.is_dir() and "cls" in p.name.lower()), None) if OCR_DIR.exists() else None

    device_str = "cpu"
    if paddle is not None:
        try:
            use_cuda = paddle.is_compiled_with_cuda() and getattr(paddle.device, "cuda").device_count() > 0
        except Exception:
            use_cuda = False
        device_str = "gpu:0" if use_cuda else "cpu"
        if not use_cuda:
            print("[WARN] Paddle not built with CUDA or no GPU visible. Using CPU.", file=sys.stderr)
    print(f"[INFO] Using device: {device_str}")

    ocr = build_ocr(det_dir, rec_dir, cls_dir, device_str)

    n_total = len(images)
    n_title = n_subtitle = n_empty = n_overwrote = n_skipped = 0
    if DEBUG_DIR: DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    for idx, img_path in enumerate(images, 1):
        rel = rel_to(img_path, images_dir)
        lab_path = (LABELS_ROOT / rel).with_suffix(".txt")
        lab_path.parent.mkdir(parents=True, exist_ok=True)

        if lab_path.exists() and not OVERWRITE and lab_path.read_text(encoding="utf-8").strip():
            n_skipped += 1
            print(f"[{idx}/{n_total}] SKIP (already labeled) — {rel}")
            continue

        im = cv2.imread(str(img_path))
        if im is None:
            lab_path.write_text("", encoding="utf-8"); n_empty += 1
            print(f"[{idx}/{n_total}] NO TITLE (image read failed) — {rel}")
            continue

        H, W = im.shape[:2]
        roi = im[0:max(1, int(H * TOP_CROP_PCT)), :, :] if 0 < TOP_CROP_PCT < 1.0 else im

        raw = ocr.ocr(roi)
        parsed = extract_ocr_lines(raw)

        lines: List[Dict[str,Any]] = []
        for poly, text, conf in parsed:
            try:
                x1,y1,x2,y2 = polygon_to_xyxy(poly)
            except Exception:
                continue
            if conf < MIN_OCR_CONF: continue
            if (y2 - y1) < MIN_HEIGHT_PX: continue
            yc = (y1 + y2)/2
            if yc > MAX_Y_PCT * H: continue
            s = line_score(x1, y1, x2, y2, text, conf, W, H, MAX_Y_PCT)
            lines.append({"x1":x1,"y1":y1,"x2":x2,"y2":y2,"text":text,"conf":conf,"score":s})

        yolo_lines: List[str] = []
        title_box = None; subtitle_box = None
        title_text = ""

        if lines:
            groups = merge_lines_into_block(lines, gap_px=GAP_PX)

            def gscore(g):
                x1,y1,x2,y2 = bbox_of_group(g)
                return sum(ln["score"] for ln in g) + 0.15*((y2-y1)/H) + 0.10*((x2-x1)/W)

            groups = sorted(groups, key=lambda g: (-gscore(g), g[0]["y1"], g[0]["x1"]))

            best = sorted(groups[0], key=lambda ln: (ln["y1"], ln["x1"]))
            t_x1, t_y1, t_x2, t_y2 = bbox_of_group(best)
            t_x1 = int(max(0, min(W-1, t_x1))); t_y1 = int(max(0, min(H-1, t_y1)))
            t_x2 = int(max(t_x1+1, min(W, t_x2))); t_y2 = int(max(t_y1+1, min(H, t_y2)))
            title_box = (t_x1, t_y1, t_x2, t_y2)
            yolo_lines.append(to_yolo_line(0, t_x1, t_y1, t_x2, t_y2, W, H))
            n_title += 1
            title_text = " ".join(ln["text"].strip() for ln in best if ln["text"]).strip()

            if SUBTITLE and len(groups) > 1:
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

        if lab_path.exists() and OVERWRITE: n_overwrote += 1
        lab_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        if yolo_lines:
            tt = f' — "{title_text[:120]}"' if title_text else ""
            sub = " +SUBTITLE" if len(yolo_lines) > 1 else ""
            print(f"[{idx}/{n_total}] FOUND{sub} — {rel}{tt}")
        else:
            n_empty += 1
            print(f"[{idx}/{n_total}] NO TITLE — {rel}")

        if DEBUG_DIR:
            dbg = im.copy()
            if title_box:
                cv2.rectangle(dbg, (title_box[0],title_box[1]), (title_box[2],title_box[3]), (0,255,0), 2)
                cv2.putText(dbg, "TITLE", (title_box[0], max(0,title_box[1]-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            if subtitle_box:
                cv2.rectangle(dbg, (subtitle_box[0],subtitle_box[1]), (subtitle_box[2],subtitle_box[3]), (255,0,0), 2)
                cv2.putText(dbg, "SUBTITLE", (subtitle_box[0], max(0,subtitle_box[1]-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
            outp = (DEBUG_DIR / rel).with_suffix(".jpg")
            outp.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(outp), dbg)

    report = {
        "processed": n_total,
        "title_boxes": n_title,
        "subtitle_boxes": n_subtitle if SUBTITLE else 0,
        "empty_label_files": n_empty,
        "overwritten": n_overwrote,
        "skipped_existing_nonempty": n_skipped,
        "params": {
            "max_y_pct": MAX_Y_PCT,
            "top_crop_pct": TOP_CROP_PCT,
            "min_height_px": MIN_HEIGHT_PX,
            "min_ocr_conf": MIN_OCR_CONF,
            "gap_px": GAP_PX,
            "subtitle": SUBTITLE,
            "device": device_str,
            "model_source": "local_if_available_else_managed",
            "overwrite": OVERWRITE,
        }
    }
    (DATASET_ROOT / "auto_label_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"[OK] YOLO labels written under: {LABELS_ROOT}")

if __name__ == "__main__":
    main()
