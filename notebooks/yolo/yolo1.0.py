from pathlib import Path
import random
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT / "data" / "yolo_titles_phase1"
TRAIN_IMAGES = DATASET_ROOT / "train" / "images"
VAL_IMAGES   = DATASET_ROOT / "val"   / "images"
TEST_IMAGES  = DATASET_ROOT / "test"  / "images"
DATA_YAML = PROJECT_ROOT / "notebooks" / "yolo" / "title_phase1.yaml"

CLASS_NAMES = ["title"]

MODEL_WEIGHTS = "yolov8s.pt"
RUN_NAME      = "yolo_titles_phase1"
PROJECT_DIR   = PROJECT_ROOT / "runs"

IMG_SIZE   = 640
EPOCHS     = 5
BATCH_SIZE = -1
DEVICE     = "cpu"
WORKERS    = 4
SEED       = 42


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sanity_checks() -> None:
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset root not found: {DATASET_ROOT}")

    for d in [TRAIN_IMAGES, VAL_IMAGES, TEST_IMAGES]:
        if not d.exists():
            raise FileNotFoundError(f"Images dir not found: {d}")

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

    n_train = len(list(TRAIN_IMAGES.glob("*")))
    n_val   = len(list(VAL_IMAGES.glob("*")))
    n_test  = len(list(TEST_IMAGES.glob("*")))
    print(f"[info] Dataset root: {DATASET_ROOT}")
    print(f"[info] Train images: {n_train}")
    print(f"[info] Val images:   {n_val}")
    print(f"[info] Test images:  {n_test}")


def main() -> None:
    set_seeds(SEED)
    sanity_checks()

    PROJECT_DIR.mkdir(parents=True, exist_ok=True)

    run_dir = PROJECT_DIR / RUN_NAME
    weights_dir = run_dir / "weights"
    last_ckpt = weights_dir / "last.pt"
    best_ckpt = weights_dir / "best.pt"


    if last_ckpt.exists():
        print("\n[info] Found existing checkpoint:")
        print(f"       {last_ckpt}")
        print("[info] Resuming training from last checkpoint...")

        model = YOLO(str(last_ckpt))
        model.train(
            resume=True,
            project=str(PROJECT_DIR),
            name=RUN_NAME,
            exist_ok=True,
            verbose=True,
        )

    else:
        print("\n[info] No existing checkpoint found.")
        print(f"[info] Starting fresh from pretrained weights: {MODEL_WEIGHTS}")

        print("[info] Creating YOLO model...")
        model = YOLO(MODEL_WEIGHTS)

        print("[info] Starting Phase 1 training (compliant-only titles)...")
        model.train(
            data=str(DATA_YAML),
            imgsz=IMG_SIZE,
            epochs=EPOCHS,
            batch=BATCH_SIZE,
            device=DEVICE,
            workers=WORKERS,
            project=str(PROJECT_DIR),
            name=RUN_NAME,
            exist_ok=True,
            verbose=True
        )

    print("\n[ok] Training run finished (either fresh or resumed).")
    print(f"    Checkpoints and logs: {run_dir}")


if __name__ == "__main__":
    main()