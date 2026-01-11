from pathlib import Path
import random
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT / "data" / "yolo_titles_all"
DATA_YAML    = PROJECT_ROOT / "notebooks" / "yolo" / "title_phase2.yaml"


PHASE1_WEIGHTS = (
    PROJECT_ROOT
    / "runs"
    / "yolo_titles_phase1"
    / "weights"
    / "best.pt"
)

RUNS_DIR = PROJECT_ROOT / "runs" / "detect"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def check_paths():
    assert DATASET_ROOT.exists(), f"{DATASET_ROOT} does not exist"
    assert DATA_YAML.exists(), f"{DATA_YAML} does not exist"
    assert PHASE1_WEIGHTS.exists(), f"{PHASE1_WEIGHTS} does not exist"

    print("[info] Using dataset root:", DATASET_ROOT)
    print("[info] Using data yaml   :", DATA_YAML)
    print("[info] Using phase1 ckpt :", PHASE1_WEIGHTS)


def main():
    check_paths()

    print("[info] Loading YOLO model from Phase-1 weights...")
    model = YOLO(str(PHASE1_WEIGHTS))

    print("[info] Starting Phase 2 training (full dataset)...")
    results = model.train(
        data=str(DATA_YAML),
        epochs=5,
        imgsz=640,
        batch=16,
        workers=4,
        device="cpu",
        project=str(RUNS_DIR),
        name="titles_phase2",
        exist_ok=True,
        patience=5,
        cos_lr=True,
        lr0=0.001,
        pretrained=True
    )

    print("[info] Training finished.")
    print("[info] Best model saved to:", results.save_dir)

    print("[info] Evaluating best model on validation set...")

    metrics = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.5,
        plots=True,
        project=str(RUNS_DIR),
        name="titles_phase2_val",
        exist_ok=True,
    )

    print("[info] mAP50:", metrics.box.map50)
    print("[info] mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    main()