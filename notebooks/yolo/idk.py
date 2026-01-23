# import pandas as pd
# import matplotlib.pyplot as plt
#
# CSV_PATH = "../../runs/detect/titles_phase2/results.csv"
#
# df = pd.read_csv(CSV_PATH)
#
# # --- Plot 1: mAP over epochs
# plt.figure()
# plt.plot(df["epoch"], df["metrics/mAP50(B)"], marker="o")
# plt.plot(df["epoch"], df["metrics/mAP50-95(B)"], marker="o")
# plt.xlabel("Epoch")
# plt.ylabel("mAP")
# plt.title("YOLO Validation mAP Over Epochs")
# plt.legend(["mAP@0.5", "mAP@0.5:0.95"])
# plt.tight_layout()
# plt.savefig("yolo_map_curves.png", dpi=200)
# plt.show()
#
# # --- Plot 2: Precision & Recall over epochs
# plt.figure()
# plt.plot(df["epoch"], df["metrics/precision(B)"], marker="o")
# plt.plot(df["epoch"], df["metrics/recall(B)"], marker="o")
# plt.xlabel("Epoch")
# plt.ylabel("Score")
# plt.title("YOLO Validation Precision/Recall Over Epochs")
# plt.legend(["Precision", "Recall"])
# plt.tight_layout()
# plt.savefig("yolo_pr_over_epochs.png", dpi=200)
# plt.show()
#
# # --- Plot 3: Train vs Val box loss
# plt.figure()
# plt.plot(df["epoch"], df["train/box_loss"], marker="o")
# plt.plot(df["epoch"], df["val/box_loss"], marker="o")
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.title("YOLO Box Loss Over Epochs")
# plt.legend(["train/box_loss", "val/box_loss"])
# plt.tight_layout()
# plt.savefig("yolo_box_loss.png", dpi=200)
# plt.show()
#
# print("Saved: yolo_map_curves.png, yolo_pr_over_epochs.png, yolo_box_loss.png")

from ultralytics import YOLO
from pathlib import Path
import numpy as np

MODEL = r"C:\Katerina\Semester 3\test_clone\jugo\runs\detect\titles_phase2\weights\best.pt"
TEST_DIR = r"C:\Katerina\Semester 3\test_clone\jugo\data\yolo_titles_all\test\images"
CONF = 0.25
IMG_SZ = 640

model = YOLO(MODEL)

num_boxes = []
top_confs = []

for img in Path(TEST_DIR).glob("*.*"):
    r = model.predict(source=str(img), conf=CONF, imgsz=IMG_SZ, verbose=False)[0]
    n = 0 if r.boxes is None else len(r.boxes)
    num_boxes.append(n)
    if n:
        top_confs.append(float(r.boxes.conf.max().cpu()))

num_boxes = np.array(num_boxes)

print("Total test images:", len(num_boxes))
print("No detection:", int((num_boxes == 0).sum()), f"({(num_boxes==0).mean():.2%})")
print("Exactly 1 box:", int((num_boxes == 1).sum()), f"({(num_boxes==1).mean():.2%})")
print("Multiple boxes:", int((num_boxes > 1).sum()), f"({(num_boxes>1).mean():.2%})")
if top_confs:
    print("Median top confidence:", float(np.median(top_confs)))
