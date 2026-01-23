#!/usr/bin/env python3
# make_bad_charts_with_labels.py — generate IBCS-non-compliant charts
# Now with YOLO title bboxes + CSV, mirroring the "good" generator.
# Default: 2500 charts under data/bad_charts_py

import os
import random
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3D proj)

# ── Quiet down font-manager spam
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# ── Safe fonts (bundled on most Linux images)
from matplotlib import rcParams
rcParams.update({
    "font.family": "DejaVu Sans",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"],
    "axes.unicode_minus": False,   # avoid minus glyph surprises
})

BAD_COLORS = [
    "#ff0000", "#00ff00", "#0000ff", "#ffff00", "#ff00ff", "#00ffff",
    "#ffa500", "#800080", "#008000", "#ffc0cb", "#00ff7f", "#8b0000"
]
UNITS = ["mEUR", "EUR", "k€", "€", "units", "%", "pcs", "kg"]

CLASS_ID_TITLE = 0  # same as the good script


def rand_label(prefix, k=6):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return [f"{prefix}{letters[i % 26]}" for i in range(k)]


def junk_background(ax):
    # faint rainbow strip to remain 'bad' but not too heavy
    grad = np.linspace(0, 1, 256)
    grad = np.vstack((grad, grad))
    ax.imshow(grad, extent=[-1, 1, -1, 1], aspect='auto', cmap='rainbow',
              alpha=0.12, zorder=-10)


def heavy_grid(ax):
    ax.grid(True, which="both", axis="both", linestyle="--",
            linewidth=1.2, alpha=0.6)


def random_title(fig, measure="Sales"):
    """
    Non-IBCS, cluttered title.
    Returns the Text object + metadata for the CSV.
    """
    entity = random.choice(["Alpha Corp", "ACME Intl.", "Globex",
                            "Umbrella Inc.", "Stark Ind."])
    unit = random.choice(UNITS)
    where = random.choice(["Global", "EMEA", "APAC", "Americas", "HQ"])
    when = random.choice(["FY2025", "H1 2025", "Q3 2025", "Jan–Dec 2025", "LTM"])

    # still intentionally cluttered but without emojis
    line2 = f"{measure} in {unit}"
    line3 = f"{where} / {when}  *WOW*"
    title_str = f"{entity} — {line2}\n{line3}"

    t = fig.suptitle(
        title_str,
        fontsize=random.choice([10, 12, 14, 16]),
        y=0.98
    )

    return t, entity, measure, unit, line3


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


# 1) Bad column/bar chart (truncated axis, random colors, rotated labels)
def bad_bar(idx):
    n = random.randint(5, 12)
    cats = rand_label("M", n)
    vals = np.abs(np.random.normal(100, 25, size=n))
    ymin = np.min(vals) - random.uniform(60, 90)   # misleading baseline
    ymax = np.max(vals) * random.uniform(0.8, 1.05)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax)
    bars = ax.bar(cats, vals, color=random.choices(BAD_COLORS, k=n),
                  edgecolor="black")
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel(random.choice(UNITS))
    heavy_grid(ax)
    ax.legend(["Series A", "Series B", "Series C", "Series D"],
              loc="upper center")
    ax.tick_params(axis='x', rotation=random.choice([45, 60, 90]))
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2,
                b.get_height(),
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=random.choice([0, 45, 90]))
    title_text, entity, measure, unit, line3 = random_title(fig, "TotAl SALE$")
    return fig, title_text, entity, measure, unit, line3


# 2) Dual-axis line+bar (mixed units, clashing scales)
def bad_dual_axis(idx):
    line = np.cumsum(np.random.normal(0, 1, size=12)) + 50
    bars = np.abs(np.random.normal(400, 120, size=12))
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax1 = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax1)
    ax2 = ax1.twinx()
    ax1.bar(months, bars, color="#00ffff", alpha=0.7,
            label="Throughput (pcs)")
    ax2.plot(months, line, color="#ff00ff", linewidth=3,
             marker="s", label="Index (%)")
    heavy_grid(ax1)
    ax1.set_ylabel("pcs")
    ax2.set_ylabel("%")
    ax1.set_ylim(random.uniform(200, 350), random.uniform(500, 900))
    ax2.set_ylim(random.uniform(-10, 10), random.uniform(60, 140))
    ax1.legend(loc="upper left", framealpha=0.9)
    ax2.legend(loc="upper right", framealpha=0.9)

    title_text, entity, measure, unit, line3 = random_title(
        fig, "ThrouGhput & IndeX"
    )
    return fig, title_text, entity, measure, unit, line3


# 3) 3D bar chart (chartjunk)
def bad_3d_bar(idx):
    fig = plt.figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.add_subplot(111, projection='3d')
    n, m = 6, 5
    xs = np.arange(n)
    ys = np.arange(m)
    xs, ys = np.meshgrid(xs, ys, indexing='ij')
    xs = xs.ravel()
    ys = ys.ravel()
    zs = np.zeros_like(xs)
    dx = 0.8 * np.ones_like(xs)
    dy = 0.8 * np.ones_like(xs)
    dz = np.abs(np.random.normal(100, 40, size=xs.size))
    colors = random.choices(BAD_COLORS, k=xs.size)
    ax.bar3d(xs, ys, zs, dx, dy, dz, shade=True,
             color=colors, edgecolor="black")
    ax.set_xticks(range(n))
    ax.set_yticks(range(m))
    ax.set_xticklabels(rand_label("Cat", n), rotation=45)
    ax.set_yticklabels(rand_label("S", m))
    ax.set_zlabel(random.choice(UNITS))
    ax.view_init(elev=30 + random.uniform(-10, 10),
                 azim=45 + random.uniform(-20, 20))

    title_text, entity, measure, unit, line3 = random_title(fig, "3D VolumE")
    return fig, title_text, entity, measure, unit, line3


# 4) Exploded pie / donut (too many slices)
def bad_pie(idx):
    k = random.randint(8, 16)
    vals = np.abs(np.random.rand(k))
    vals /= vals.sum()
    labels = [f"Seg {i + 1}" for i in range(k)]
    explode = np.random.rand(k) * 0.3

    fig, ax = plt.subplots(figsize=(7.5, 7.5), layout="constrained")
    junk_background(ax)
    wedges, texts, autotexts = ax.pie(
        vals,
        explode=explode,
        labels=labels,
        autopct=lambda p: f"{p:.0f}%",
        colors=random.choices(BAD_COLORS, k=k),
        startangle=random.randint(0, 300),
        shadow=True,
    )
    centre = Circle((0, 0), 0.35, fc="white")
    ax.add_artist(centre)
    ax.text(0, 0, "WOW!", ha="center", va="center", fontsize=18, alpha=0.4)

    title_text, entity, measure, unit, line3 = random_title(
        fig, "Share of Somethings"
    )
    return fig, title_text, entity, measure, unit, line3


# 5) Rainbow heatmap
def bad_heatmap(idx):
    a = np.random.rand(12, 20) ** 3
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax)
    ax.imshow(a.T, aspect="auto", cmap="rainbow", interpolation="nearest")
    ax.set_xlabel("WeeKs")
    ax.set_ylabel("MonTHs")
    ax.set_xticks(np.arange(0, 12, 3))
    ax.set_yticks(np.arange(0, 20, 2))
    heavy_grid(ax)

    title_text, entity, measure, unit, line3 = random_title(
        fig, "HeaT Intensity (Rainbow!)"
    )
    return fig, title_text, entity, measure, unit, line3


# 6) Busy radar/spider
def bad_radar(idx):
    features = rand_label("F", 10)
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
    angles += angles[:1]
    r1 = np.abs(np.random.normal(0.6, 0.25, len(features))).tolist()
    r1 += r1[:1]
    r2 = np.abs(np.random.normal(0.6, 0.25, len(features))).tolist()
    r2 += r2[:1]

    fig = plt.figure(figsize=(7, 7), layout="constrained")
    ax = plt.subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(features, fontsize=9)
    ax.set_rlabel_position(0)
    ax.plot(angles, r1, linewidth=3, color="#ff00ff",
            label="Model A", marker="o")
    ax.fill(angles, r1, alpha=0.3, color="#ff00ff")
    ax.plot(angles, r2, linewidth=3, color="#00ffff",
            label="Model B", marker="s")
    ax.fill(angles, r2, alpha=0.3, color="#00ffff")
    ax.legend(loc="upper left", bbox_to_anchor=(0.95, 1.15))

    title_text, entity, measure, unit, line3 = random_title(
        fig, "SPIDER SCORE"
    )
    return fig, title_text, entity, measure, unit, line3


# 7) Stacked area
def bad_stacked_area(idx):
    x = np.arange(1, 25)
    y1 = np.abs(np.random.normal(50, 15, size=x.size))
    y2 = np.abs(np.random.normal(40, 12, size=x.size))
    y3 = np.abs(np.random.normal(30, 10, size=x.size))

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax)
    ax.stackplot(x, y1, y2, y3,
                 labels=["Alpha", "Beta", "Gamma"],
                 colors=[random.choice(BAD_COLORS) for _ in range(3)],
                 alpha=0.7)
    heavy_grid(ax)
    ax.set_xlim(5, 22)  # chop edges; misleading
    ax.set_ylabel(random.choice(UNITS))
    ax.legend(loc="best", framealpha=0.8)
    ax.annotate("Peak!!",
                xy=(np.argmax(y1 + y2 + y3),
                    np.max(y1 + y2 + y3)),
                xytext=(15, np.max(y1 + y2 + y3) + 20),
                arrowprops=dict(arrowstyle="->"))

    title_text, entity, measure, unit, line3 = random_title(
        fig, "StAcKeD TrenDZ"
    )
    return fig, title_text, entity, measure, unit, line3


# 8) Scatter/bubble
def bad_bubble(idx):
    n = random.randint(40, 120)
    x = np.random.rand(n) * random.uniform(50, 500)
    y = np.random.rand(n) * random.uniform(10, 1000)
    s = (np.random.rand(n) ** 2) * random.uniform(200, 4000)
    c = np.random.rand(n)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax)
    ax.scatter(x, y, s=s, c=c, cmap="rainbow",
               alpha=0.8, edgecolors="black")
    ax.set_aspect(random.choice([0.5, 1.0, 2.0]))
    heavy_grid(ax)
    ax.set_xlabel("ScoreX")
    ax.set_ylabel("ScoreY")  # no units
    ax.legend(["Bubbles!"], loc="lower right")

    title_text, entity, measure, unit, line3 = random_title(
        fig, "BubBle BlasT"
    )
    return fig, title_text, entity, measure, unit, line3


BAD_MAKERS = [
    bad_bar, bad_dual_axis, bad_3d_bar, bad_pie,
    bad_heatmap, bad_radar, bad_stacked_area, bad_bubble
]


def main():
    ap = argparse.ArgumentParser(
        description="Generate IBCS-non-compliant charts with YOLO title labels."
    )
    ap.add_argument(
        "--n", type=int, default=2500,     # now matches the good generator
        help="number of charts (dashboards) to generate"
    )
    ap.add_argument(
        "--outdir", type=str, default="data/bad_charts_py",
        help="output root directory"
    )
    ap.add_argument("--seed", type=int, default=42,
                    help="random seed")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    outdir = Path(args.outdir)
    img_dir = outdir / "images"
    lbl_dir = outdir / "labels"
    csv_path = outdir / "bad_title_ground_truth.csv"

    outdir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(exist_ok=True)
    lbl_dir.mkdir(exist_ok=True)

    rows = []

    for i in range(args.n):
        maker = random.choice(BAD_MAKERS)
        chart_type = maker.__name__.replace("bad_", "")
        img_name = f"bad_dashboard_{i:04d}_{chart_type}.png"
        lbl_name = f"bad_dashboard_{i:04d}_{chart_type}.txt"
        img_path = img_dir / img_name
        lbl_path = lbl_dir / lbl_name

        try:
            fig, title_text, entity, measure, unit, line3 = maker(i)

            # compute bbox + normalized YOLO coords
            (x_min, y_min, x_max, y_max,
             xc_n, yc_n, w_n, h_n) = get_title_bbox_yolo(fig, [title_text])

            # IMPORTANT: no bbox_inches="tight" to keep coords consistent
            fig.savefig(img_path, dpi=200)
            plt.close(fig)

            # YOLO label file
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.write(
                    f"{CLASS_ID_TITLE} "
                    f"{xc_n:.6f} {yc_n:.6f} {w_n:.6f} {h_n:.6f}\n"
                )

            rows.append(
                {
                    "image_path": str(img_path),
                    "label_path": str(lbl_path),
                    "chart_type": chart_type,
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

            if (i + 1) % 50 == 0 or (i + 1) == args.n:
                print(f"[{i+1}/{args.n}] -> {img_path}")

        except Exception as e:
            print(f"[WARN] #{i+1} {maker.__name__}: {e}")
            try:
                plt.close(fig)
            except Exception:
                pass

    if rows:
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")
        print(f"[ok] Generated {len(rows)} bad dashboards in {outdir}")
        print(f"[ok] Ground-truth CSV: {csv_path}")
    else:
        print("[WARN] No rows generated; CSV not written.")


if __name__ == "__main__":
    main()