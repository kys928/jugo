#!/usr/bin/env python3
# IBCS-style charts in Python (matplotlib) — synthetic data with title coordinates
# Generates 2500 dashboards + YOLO labels for the 3-line IBCS title block.

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # for scripts
import matplotlib.pyplot as plt
from pathlib import Path

# ----------------- CONFIG -----------------
# Save under data/ so it matches clean_dashboards.py GOOD_ROOT
OUTDIR = Path("data/ibcs_charts_py")
IMG_DIR = OUTDIR / "images"
LBL_DIR = OUTDIR / "labels"
CSV_PATH = OUTDIR / "ibcs_title_ground_truth.csv"

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(LBL_DIR, exist_ok=True)

N_DASHBOARDS = 2500       # how many dashboards you want
CLASS_ID_TITLE = 0        # YOLO class id
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)


# ---------- Fake data generator ----------
def make_fake_df():
    months = ["Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]
    PL = np.round(np.random.uniform(650, 900, size=12), 1)
    AC = np.round(
        PL + np.concatenate(
            [np.random.normal(-40, 40, 6), np.random.normal(40, 40, 6)]
        ),
        1,
    )
    PY = np.round(PL * np.random.uniform(0.9, 1.05, size=12), 1)

    df = pd.DataFrame({"month": months, "PL": PL, "AC": AC, "PY": PY})
    df["abs_var"] = df["AC"] - df["PL"]
    df["rel_var"] = (df["AC"] / df["PL"] - 1.0) * 100.0
    return df


# ---------- Title helper (IBCS 3-line) ----------
def ibcs_title(fig, entity, measure, unit, line3):
    """
    Draws the 3-line IBCS title block and returns the 3 Text objects.
    """
    t1 = fig.text(0.02, 0.98, entity, fontsize=12, ha="left", va="top")
    t2 = fig.text(
        0.02,
        0.955,
        r"$\bf{" + measure + "}$" + f" in {unit}",
        fontsize=12,
        ha="left",
        va="top",
    )
    t3 = fig.text(
        0.02,
        0.925,
        line3,
        fontsize=10,
        ha="left",
        va="top",
        color="#555",
    )
    return [t1, t2, t3]


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)


# ---------- Compute union bbox of title texts ----------
def get_title_bbox_yolo(fig, title_texts):
    """
    Given a list of Text artists, compute:
    - pixel bbox (origin top-left)
    - YOLO normalized (x_center, y_center, w, h)

    Returns:
        (x_min, y_min, x_max, y_max, xc_norm, yc_norm, w_norm, h_norm)
    """
    # Make sure layout is drawn so text positions are known
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    bboxes = [txt.get_window_extent(renderer=renderer) for txt in title_texts]

    x0 = min(b.x0 for b in bboxes)
    y0 = min(b.y0 for b in bboxes)
    x1 = max(b.x1 for b in bboxes)
    y1 = max(b.y1 for b in bboxes)

    # Canvas size in pixels
    W, H = fig.canvas.get_width_height()

    # Convert from bottom-left origin (matplotlib) to top-left origin (image)
    x_min = x0
    x_max = x1
    y_min_top = H - y1
    y_max_top = H - y0

    # YOLO normalized center + width/height
    x_center = (x_min + x_max) / 2.0
    y_center = (y_min_top + y_max_top) / 2.0
    box_w = x_max - x_min
    box_h = y_max_top - y_min_top

    xc_norm = x_center / W
    yc_norm = y_center / H
    w_norm = box_w / W
    h_norm = box_h / H

    return x_min, y_min_top, x_max, y_max_top, xc_norm, yc_norm, w_norm, h_norm


# ---------- Chart types ----------
def chart_grouped(df, img_path, lbl_path):
    fig, ax = plt.subplots(figsize=(10, 4.5))  # keep same proportions
    width = 0.35
    x = np.arange(len(df))

    ax.bar(
        x - width / 2,
        df["PL"],
        width=width,
        label="PL",
        color="#D9D9D9",
        edgecolor="#4D4D4D",
        linewidth=0.6,
    )
    ax.bar(
        x + width / 2,
        df["AC"],
        width=width,
        label="AC",
        color="#4D4D4D",
        edgecolor="#000000",
        linewidth=0.6,
    )
    ax.scatter(
        x + width / 2,
        df["PY"],
        s=18,
        facecolor="white",
        edgecolor="#000000",
        linewidth=0.8,
        label="PY",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(df["month"])
    ax.set_ylabel("mEUR")
    style_axes(ax)
    ax.legend(loc="best", frameon=False, ncol=3)

    entity = "Alpha Corporation"
    measure = "Sales"
    unit = "mEUR"
    line3 = "Jan–Dec 2025, AC vs PL (markers: PY)"
    title_texts = ibcs_title(fig, entity, measure, unit, line3)

    x_min, y_min, x_max, y_max, xc_n, yc_n, w_n, h_n = get_title_bbox_yolo(
        fig, title_texts
    )
    fig.savefig(img_path, dpi=200)
    plt.close(fig)

    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write(
            f"{CLASS_ID_TITLE} "
            f"{xc_n:.6f} {yc_n:.6f} {w_n:.6f} {h_n:.6f}\n"
        )

    return entity, measure, unit, line3, x_min, y_min, x_max, y_max, xc_n, yc_n, w_n, h_n


def chart_abs_variance(df, img_path, lbl_path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(df))
    vals = df["abs_var"]
    colors = np.where(vals >= 0, "#4CAF50", "#D32F2F")
    ax.bar(x, vals, color=colors, edgecolor="#000000", linewidth=0.6)
    ax.axhline(0, color="#000000", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["month"])
    ax.set_ylabel("mEUR")
    style_axes(ax)

    entity = "Alpha Corporation"
    measure = "Sales variance"
    unit = "mEUR"
    line3 = "Jan–Dec 2025, Δ = AC − PL"
    title_texts = ibcs_title(fig, entity, measure, unit, line3)

    x_min, y_min, x_max, y_max, xc_n, yc_n, w_n, h_n = get_title_bbox_yolo(
        fig, title_texts
    )
    fig.savefig(img_path, dpi=200)
    plt.close(fig)

    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write(
            f"{CLASS_ID_TITLE} "
            f"{xc_n:.6f} {yc_n:.6f} {w_n:.6f} {h_n:.6f}\n"
        )

    return entity, measure, unit, line3, x_min, y_min, x_max, y_max, xc_n, yc_n, w_n, h_n


def chart_rel_variance(df, img_path, lbl_path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(df))
    vals = df["rel_var"]
    colors = np.where(vals >= 0, "#4CAF50", "#D32F2F")
    ax.bar(x, vals, color=colors, edgecolor="#000000", linewidth=0.6)
    ax.axhline(0, color="#000000", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["month"])
    ax.set_ylabel("%")
    style_axes(ax)

    entity = "Alpha Corporation"
    measure = "Sales variance"
    unit = "%"
    line3 = "Jan–Dec 2025, (AC / PL − 1)"
    title_texts = ibcs_title(fig, entity, measure, unit, line3)

    x_min, y_min, x_max, y_max, xc_n, yc_n, w_n, h_n = get_title_bbox_yolo(
        fig, title_texts
    )
    fig.savefig(img_path, dpi=200)
    plt.close(fig)

    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write(
            f"{CLASS_ID_TITLE} "
            f"{xc_n:.6f} {yc_n:.6f} {w_n:.6f} {h_n:.6f}\n"
        )

    return entity, measure, unit, line3, x_min, y_min, x_max, y_max, xc_n, yc_n, w_n, h_n


def chart_reference(df, img_path, lbl_path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(df))
    ax.bar(
        x,
        df["AC"],
        color="#4D4D4D",
        edgecolor="#000000",
        linewidth=0.6,
        label="AC",
    )
    pl_avg = df["PL"].mean()
    ax.axhline(pl_avg, linestyle="--", color="#000000", linewidth=1.0)
    ax.text(
        len(df) - 0.5,
        pl_avg,
        f" PL avg: {pl_avg:.1f}",
        va="bottom",
        ha="right",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(df["month"])
    ax.set_ylabel("mEUR")
    style_axes(ax)
    ax.legend(loc="best", frameon=False)

    entity = "Alpha Corporation"
    measure = "Sales"
    unit = "mEUR"
    line3 = f"Jan–Dec 2025, AC (ref: PL avg = {pl_avg:.1f})"
    title_texts = ibcs_title(fig, entity, measure, unit, line3)

    x_min, y_min, x_max, y_max, xc_n, yc_n, w_n, h_n = get_title_bbox_yolo(
        fig, title_texts
    )
    fig.savefig(img_path, dpi=200)
    plt.close(fig)

    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write(
            f"{CLASS_ID_TITLE} "
            f"{xc_n:.6f} {yc_n:.6f} {w_n:.6f} {h_n:.6f}\n"
        )

    return entity, measure, unit, line3, x_min, y_min, x_max, y_max, xc_n, yc_n, w_n, h_n


# ---------- Main loop: generate dashboards ----------
def main():
    rows = []
    chart_fns = [chart_grouped, chart_abs_variance, chart_rel_variance, chart_reference]

    for i in range(N_DASHBOARDS):
        df = make_fake_df()
        chart_fn = np.random.choice(chart_fns)

        img_name = f"ibcs_dashboard_{i:04d}.png"
        lbl_name = f"ibcs_dashboard_{i:04d}.txt"
        img_path = IMG_DIR / img_name
        lbl_path = LBL_DIR / lbl_name

        (
            entity,
            measure,
            unit,
            line3,
            x_min,
            y_min,
            x_max,
            y_max,
            xc_n,
            yc_n,
            w_n,
            h_n,
        ) = chart_fn(df, img_path, lbl_path)

        rows.append(
            {
                "image_path": str(img_path),
                "label_path": str(lbl_path),
                "entity": entity,
                "measure": measure,
                "unit": unit,
                "line3": line3,
                "x_min_px": x_min,
                "y_min_px": y_min,
                "x_max_px": x_max,
                "y_max_px": y_max,
                "xc_norm": xc_n,
                "yc_norm": yc_n,
                "w_norm": w_n,
                "h_norm": h_n,
            }
        )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CSV_PATH, index=False, encoding="utf-8")
    print(f"[ok] Generated {len(rows)} dashboards in {OUTDIR}")
    print(f"[ok] Ground-truth CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()