#!/usr/bin/env python3
"""
Jugo_YOLOv8_TitleTrainer.py — single-file trainer for IBCS title detector.
- No argparse; all configuration is hardcoded below.
- Trains YOLOv8 on PAGE_TITLE / SUBTITLE.
- Disables heavy augs (OCR-friendly), uses AdamW + cosine decay.
- Saves: best.pt, clean PyTorch state_dict.pth, and OCR-ready JSON (+ crops).
"""

from __future__ import annotations
import os, json, math, random
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

# =========================
# Hardcoded configuration
# =========================
# Dataset folders (standard Ultralytics layout: split/images + split/labels)
DATASET_ROOT = Path("/workspace/Jugo/Dataset").resolve()
TRAIN_IMAGES_DIR = DATASET_ROOT / "train" / "images"
VAL_IMAGES_DIR   = DATASET_ROOT / "val"   / "images"
TEST_IMAGES_DIR  = DATASET_ROOT / "test"  / "images"

# Class names (index order matters)
CLASSES: List[str] = [
    "PAGE_TITLE",
    "SUBTITLE",
]

# Training run & model
PRETRAINED_WEIGHTS = "yolov8s.pt"  # or "yolov8n.pt" for faster prototyping
PROJECT_DIR = Path("/workspace/Jugo/runs").resolve()
RUN_NAME    = "det_titles"

# Core hyperparameters
IMG_SIZE      = 640
EPOCHS        = 20
PATIENCE      = 5     # early stop patience (epochs without val improvement)
BATCH_SIZE    = -1     # -1 lets Ultralytics auto-tune batch size for your GPU
DEVICE        = 0      # GPU index or "cpu"
SEED          = 42
WORKERS       = 8

# Optimizer & schedule
OPTIMIZER     = "AdamW"
LR0           = 0.006     # initial LR
COS_LR        = True       # cosine annealing schedule
WARMUP_EPOCHS = 3.0
WEIGHT_DECAY  = 8e-3

# Loss gains
LOSS_BOX_GAIN = 8.0
LOSS_CLS_GAIN = 0.5
LOSS_DFL_GAIN = 1.5
LABEL_SMOOTH  = 0.05

# OCR-friendly augmentations (minimal distortions)
CLOSE_MOSAIC = 0.0
MOSAIC      = 0.0
MIXUP       = 0.0
PERSPECTIVE = 0.0
DEGREES     = 2.0
TRANSLATE   = 0.02
SCALE       = 0.05
SHEAR       = 0.0
FLIP_LR     = 0.0
FLIP_UD     = 0.0
HSV_H       = 0.004
HSV_S       = 0.15
HSV_V       = 0.15




# Validation / prediction thresholds
CONF_THRES = 0.15
IOU_THRES  = 0.70

# Output artefacts
WEIGHTS_DIR          = PROJECT_DIR / RUN_NAME / "weights"
STATE_DICT_PATH      = WEIGHTS_DIR / "state_dict.pth"
OCR_CROPS_DIR        = PROJECT_DIR / RUN_NAME / "yolo_crops"
OCR_JSON_PATH        = PROJECT_DIR / RUN_NAME / "ocr_inputs.json"

# File types to scan for predictions
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# ==================================================
# Helpers
# ==================================================

def ensure_dirs() -> None:
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    OCR_CROPS_DIR.mkdir(parents=True, exist_ok=True)



def list_images(folder: Path) -> List[Path]:
    return [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in IMG_EXTS]


def clamp(val: float, lo: int, hi: int) -> int:
    return max(lo, min(int(val), hi))


def save_crops_and_json(model: YOLO, images: List[Path], out_json: Path) -> None:
    """Run predictions on images; save tight crops for OCR; write a single JSON array."""
    results = model.predict(
        images,
        imgsz=IMG_SIZE,
        conf=CONF_THRES,
        iou=IOU_THRES,
        save=False,
        stream=True,
        device=DEVICE,
        verbose=False,
    )

    out_records: List[Dict[str, Any]] = []
    names = model.names  # {idx: class_name}

    for r in results:
        im_path = Path(r.path)
        H, W = int(r.orig_shape[0]), int(r.orig_shape[1])
        dets = []

        # Load image once if we have boxes
        need_image = r.boxes is not None and len(r.boxes) > 0
        im = Image.open(im_path).convert("RGB") if need_image else None

        if need_image:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls  = r.boxes.cls.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()

            for k, (b, c, p) in enumerate(zip(xyxy, cls, conf)):
                x1, y1, x2, y2 = b.tolist()
                # Clamp and round for crop
                left   = clamp(math.floor(x1), 0, W)
                top    = clamp(math.floor(y1), 0, H)
                right  = clamp(math.ceil(x2),  0, W)
                bottom = clamp(math.ceil(y2),  0, H)
                if right <= left or bottom <= top:
                    continue  # skip degenerate

                # Save crop
                crop_name = f"{im_path.stem}_det{k:03d}.png"
                crop_path = OCR_CROPS_DIR / crop_name
                assert im is not None
                im.crop((left, top, right, bottom)).save(crop_path)

                dets.append({
                    "class": names[int(c)],             # e.g., "PAGE_TITLE"
                    "conf": float(p),
                    "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    "bbox_norm": [x1/W, y1/H, x2/W, y2/H],
                    "crop_path": crop_path.as_posix(),
                })

        out_records.append({
            "image_path": im_path.as_posix(),
            "page_size": {"w": W, "h": H},
            "title_candidates": dets,
            "reading_order_hint": "top_to_bottom_left_to_right",
        })

    out_json.write_text(json.dumps(out_records, indent=2), encoding="utf-8")


# ==================================================
# Main pipeline
# ==================================================

def main() -> None:
    # Reproducibility
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    ensure_dirs()
    # Build in-memory dataset config (no YAML written)
    data_cfg = {
        "path": DATASET_ROOT.as_posix(),
        "train": TRAIN_IMAGES_DIR.as_posix(),
        "val": VAL_IMAGES_DIR.as_posix(),
        "test": TEST_IMAGES_DIR.as_posix(),
        "names": CLASSES,
    }

    # Create & train model
    model = YOLO(PRETRAINED_WEIGHTS)

    model.train(
        data=data_cfg,
        imgsz=IMG_SIZE,
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,
        seed=SEED,
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        optimizer=OPTIMIZER,
        lr0=LR0,
        cos_lr=COS_LR,
        warmup_epochs=WARMUP_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        box=LOSS_BOX_GAIN,
        cls=LOSS_CLS_GAIN,
        dfl=LOSS_DFL_GAIN,
        label_smoothing=LABEL_SMOOTH,
        mosaic=MOSAIC,
        mixup=MIXUP,
        perspective=PERSPECTIVE,
        degrees=DEGREES,
        translate=TRANSLATE,
        scale=SCALE,
        shear=SHEAR,
        fliplr=FLIP_LR,
        flipud=FLIP_UD,
        hsv_h=HSV_H,
        hsv_s=HSV_S,
        hsv_v=HSV_V,
        rect=True,      # rectangular training batches help for diverse aspect ratios
        plots=True,
        verbose=True,
        exist_ok=True,
    )

    # Load best checkpoint to export clean state_dict and to run val predictions
    best_ckpt = WEIGHTS_DIR / "best.pt"
    if not best_ckpt.exists():
        # Fallback: try to resolve weights dir (Ultralytics ensures this path)
        raise FileNotFoundError(f"Best checkpoint not found at {best_ckpt}")

    best_model = YOLO(str(best_ckpt))

    # Save a clean state_dict (framework-portable weights)
    torch.save(best_model.model.state_dict(), STATE_DICT_PATH)

    # Build val image list and export OCR JSON (+ crops)
    val_images = list_images(VAL_IMAGES_DIR)
    if len(val_images) == 0:
        raise RuntimeError(f"No validation images found in {VAL_IMAGES_DIR}")

    save_crops_and_json(best_model, val_images, OCR_JSON_PATH)

    print("\n=== Training complete ===")
    print(f"Best checkpoint:   {best_ckpt}")
    print(f"State dict:        {STATE_DICT_PATH}")
    print(f"OCR crops folder:  {OCR_CROPS_DIR}")
    print(f"OCR JSON:          {OCR_JSON_PATH}")


if __name__ == "__main__":
    main()
