#!/usr/bin/env python3
# make_bad_charts_fixed.py — generate ~5k intentionally IBCS-non-compliant charts
# Fixes: robust fonts (no Impact/Papyrus/etc), no emojis, less layout drama, quieter logs

import os, random, argparse, math, logging
import numpy as np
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
    "#ff0000","#00ff00","#0000ff","#ffff00","#ff00ff","#00ffff",
    "#ffa500","#800080","#008000","#ffc0cb","#00ff7f","#8b0000"
]
UNITS = ["mEUR","EUR","k€","€","units","%","pcs","kg"]

def rand_label(prefix, k=6):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return [f"{prefix}{letters[i%26]}" for i in range(k)]

def junk_background(ax):
    # faint rainbow strip to remain 'bad' but not too heavy
    grad = np.linspace(0, 1, 256)
    grad = np.vstack((grad, grad))
    ax.imshow(grad, extent=[-1,1,-1,1], aspect='auto', cmap='rainbow', alpha=0.12, zorder=-10)

def heavy_grid(ax):
    ax.grid(True, which="both", axis="both", linestyle="--", linewidth=1.2, alpha=0.6)

def random_title(fig, measure="Sales"):
    entity = random.choice(["Alpha Corp","ACME Intl.","Globex","Umbrella Inc.","Stark Ind."])
    unit = random.choice(UNITS)
    where = random.choice(["Global","EMEA","APAC","Americas","HQ"])
    when = random.choice(["FY2025","H1 2025","Q3 2025","Jan–Dec 2025","LTM"])
    # No emoji to avoid missing glyphs; still intentionally cluttered
    fig.suptitle(f"{entity} — {measure} in {unit}\n{where} / {when}  *WOW*",
                 fontsize=random.choice([10,12,14,16]),
                 y=0.98)

def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Use constrained layout (fewer failures vs tight_layout on mass gen)
    try:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    finally:
        plt.close(fig)

# 1) Bad column/bar chart (truncated axis, random colors, rotated labels)
def bad_bar(idx):
    n = random.randint(5, 12)
    cats = rand_label("M", n)
    vals = np.abs(np.random.normal(100, 25, size=n))
    ymin = np.min(vals) - random.uniform(60, 90)   # misleading baseline
    ymax = np.max(vals) * random.uniform(0.8, 1.05)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax)
    bars = ax.bar(cats, vals, color=random.choices(BAD_COLORS, k=n), edgecolor="black")
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel(random.choice(UNITS))
    heavy_grid(ax)
    ax.legend(["Series A","Series B","Series C","Series D"], loc="upper center")
    ax.tick_params(axis='x', rotation=random.choice([45, 60, 90]))
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height(), f"{b.get_height():.1f}",
                ha="center", va="bottom", fontsize=8, rotation=random.choice([0, 45, 90]))
    random_title(fig, "TotAl SALE$")
    return fig

# 2) Dual-axis line+bar (mixed units, clashing scales)
def bad_dual_axis(idx):
    line = np.cumsum(np.random.normal(0, 1, size=12)) + 50
    bars = np.abs(np.random.normal(400, 120, size=12))
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    fig, ax1 = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax1)
    ax2 = ax1.twinx()
    ax1.bar(months, bars, color="#00ffff", alpha=0.7, label="Throughput (pcs)")
    ax2.plot(months, line, color="#ff00ff", linewidth=3, marker="s", label="Index (%)")
    heavy_grid(ax1)
    ax1.set_ylabel("pcs"); ax2.set_ylabel("%")
    ax1.set_ylim(random.uniform(200, 350), random.uniform(500, 900))
    ax2.set_ylim(random.uniform(-10, 10), random.uniform(60, 140))
    ax1.legend(loc="upper left", framealpha=0.9); ax2.legend(loc="upper right", framealpha=0.9)
    random_title(fig, "ThrouGhput & IndeX")
    return fig

# 3) 3D bar chart (chartjunk)
def bad_3d_bar(idx):
    fig = plt.figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.add_subplot(111, projection='3d')
    n, m = 6, 5
    xs = np.arange(n); ys = np.arange(m)
    xs, ys = np.meshgrid(xs, ys, indexing='ij')
    xs = xs.ravel(); ys = ys.ravel()
    zs = np.zeros_like(xs)
    dx = 0.8*np.ones_like(xs); dy = 0.8*np.ones_like(xs)
    dz = np.abs(np.random.normal(100, 40, size=xs.size))
    colors = random.choices(BAD_COLORS, k=xs.size)
    ax.bar3d(xs, ys, zs, dx, dy, dz, shade=True, color=colors, edgecolor="black")
    ax.set_xticks(range(n)); ax.set_yticks(range(m))
    ax.set_xticklabels(rand_label("Cat", n), rotation=45)
    ax.set_yticklabels(rand_label("S", m))
    ax.set_zlabel(random.choice(UNITS))
    ax.view_init(elev=30+random.uniform(-10, 10), azim=45+random.uniform(-20, 20))
    random_title(fig, "3D VolumE")
    return fig

# 4) Exploded pie / donut (too many slices)
def bad_pie(idx):
    k = random.randint(8, 16)
    vals = np.abs(np.random.rand(k)); vals /= vals.sum()
    labels = [f"Seg {i+1}" for i in range(k)]
    explode = np.random.rand(k) * 0.3
    fig, ax = plt.subplots(figsize=(7.5, 7.5), layout="constrained")
    junk_background(ax)
    wedges, texts, autotexts = ax.pie(
        vals, explode=explode, labels=labels,
        autopct=lambda p: f"{p:.0f}%",
        colors=random.choices(BAD_COLORS, k=k),
        startangle=random.randint(0, 300),
        shadow=True
    )
    centre = Circle((0, 0), 0.35, fc="white")
    ax.add_artist(centre)
    ax.text(0, 0, "WOW!", ha="center", va="center", fontsize=18, alpha=0.4)
    random_title(fig, "Share of Somethings")
    return fig

# 5) Rainbow heatmap
def bad_heatmap(idx):
    a = np.random.rand(12, 20) ** 3
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax)
    ax.imshow(a.T, aspect="auto", cmap="rainbow", interpolation="nearest")
    ax.set_xlabel("WeeKs"); ax.set_ylabel("MonTHs")
    ax.set_xticks(np.arange(0, 12, 3)); ax.set_yticks(np.arange(0, 20, 2))
    heavy_grid(ax)
    random_title(fig, "HeaT Intensity (Rainbow!)")
    return fig

# 6) Busy radar/spider
def bad_radar(idx):
    features = rand_label("F", 10)
    angles = np.linspace(0, 2*np.pi, len(features), endpoint=False).tolist()
    angles += angles[:1]
    r1 = np.abs(np.random.normal(0.6, 0.25, len(features))).tolist(); r1 += r1[:1]
    r2 = np.abs(np.random.normal(0.6, 0.25, len(features))).tolist(); r2 += r2[:1]
    fig = plt.figure(figsize=(7, 7), layout="constrained")
    ax = plt.subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(features, fontsize=9)
    ax.set_rlabel_position(0)
    ax.plot(angles, r1, linewidth=3, color="#ff00ff", label="Model A", marker="o")
    ax.fill(angles, r1, alpha=0.3, color="#ff00ff")
    ax.plot(angles, r2, linewidth=3, color="#00ffff", label="Model B", marker="s")
    ax.fill(angles, r2, alpha=0.3, color="#00ffff")
    ax.legend(loc="upper left", bbox_to_anchor=(0.95, 1.15))
    random_title(fig, "SPIDER SCORE")
    return fig

# 7) Stacked area
def bad_stacked_area(idx):
    x = np.arange(1, 25)
    y1 = np.abs(np.random.normal(50, 15, size=x.size))
    y2 = np.abs(np.random.normal(40, 12, size=x.size))
    y3 = np.abs(np.random.normal(30, 10, size=x.size))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax)
    ax.stackplot(x, y1, y2, y3, labels=["Alpha","Beta","Gamma"],
                 colors=[random.choice(BAD_COLORS) for _ in range(3)], alpha=0.7)
    heavy_grid(ax)
    ax.set_xlim(5, 22)  # chop edges; misleading
    ax.set_ylabel(random.choice(UNITS))
    ax.legend(loc="best", framealpha=0.8)
    ax.annotate("Peak!!", xy=(np.argmax(y1+y2+y3), np.max(y1+y2+y3)),
                xytext=(15, np.max(y1+y2+y3)+20),
                arrowprops=dict(arrowstyle="->"))
    random_title(fig, "StAcKeD TrenDZ")
    return fig

# 8) Scatter/bubble
def bad_bubble(idx):
    n = random.randint(40, 120)
    x = np.random.rand(n) * random.uniform(50, 500)
    y = np.random.rand(n) * random.uniform(10, 1000)
    s = (np.random.rand(n)**2) * random.uniform(200, 4000)
    c = np.random.rand(n)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    junk_background(ax)
    ax.scatter(x, y, s=s, c=c, cmap="rainbow", alpha=0.8, edgecolors="black")
    ax.set_aspect(random.choice([0.5, 1.0, 2.0]))
    heavy_grid(ax)
    ax.set_xlabel("ScoreX"); ax.set_ylabel("ScoreY")  # no units
    ax.legend(["Bubbles!"], loc="lower right")
    random_title(fig, "BubBle BlasT")
    return fig

BAD_MAKERS = [
    bad_bar, bad_dual_axis, bad_3d_bar, bad_pie,
    bad_heatmap, bad_radar, bad_stacked_area, bad_bubble
]

def main():
    ap = argparse.ArgumentParser(description="Generate IBCS-non-compliant charts (robust).")
    ap.add_argument("--n", type=int, default=5000, help="number of charts to generate")
    ap.add_argument("--outdir", type=str, default="bad_charts", help="output directory")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    for i in range(1, args.n + 1):
        maker = random.choice(BAD_MAKERS)
        try:
            fig = maker(i)
            name = maker.__name__.replace("bad_", "")
            path = os.path.join(args.outdir, f"{i:05d}_{name}.png")
            save(fig, path)
            if i % 200 == 0:
                print(f"[{i}/{args.n}] -> {path}")
        except Exception as e:
            # keep going even if one plot style chokes
            print(f"[WARN] #{i} {maker.__name__}: {e}")

    print(f"Done. Saved ~{args.n} charts to: {args.outdir}")

if __name__ == "__main__":
    main()
