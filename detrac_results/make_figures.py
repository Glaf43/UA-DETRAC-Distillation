"""Build comparison figures + markdown tables for UA-DETRAC results.

Usage: python make_figures.py   (reads data/*.csv, writes figures/*.png and tables.md)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA, FIG = ROOT / "data", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# file stem -> (display name, family)
MODELS = [
    ("yolo26n", "YOLO26-n", "YOLO26"),
    ("yolo26s", "YOLO26-s", "YOLO26"),
    ("yolo26m", "YOLO26-m", "YOLO26"),
    ("yolo26l", "YOLO26-L", "YOLO26"),
    ("yolo26l_dinov3", "YOLO26-L + DINOv3", "DINOv3"),
    ("yolo26l_dinov3_convnext", "YOLO26-L + DINOv3-ConvNeXt", "DINOv3-ConvNeXt"),
]
FAMILY_COLOR = {"YOLO26": "#257de0", "DINOv3": "#f47230", "DINOv3-ConvNeXt": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
WEATHER = ["sunny", "cloudy", "rainy", "night"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

frames = []
for stem, name, fam in MODELS:
    df = pd.read_csv(DATA / f"{stem}.csv")
    df["model"], df["family"] = name, fam
    frames.append(df)
df = pd.concat(frames, ignore_index=True)
allrows = df[df.subset == "all"].set_index("model").loc[[m[1] for m in MODELS]]
names = list(allrows.index)
colors = [FAMILY_COLOR[f] for f in allrows.family]
short = [n.replace("YOLO26-L + ", "L + ") for n in names]


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def family_legend(fig, **kw):
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9, color=c, label=f)
               for f, c in FAMILY_COLOR.items()]
    fig.legend(handles=handles, frameon=False, ncol=3, labelcolor=TEXT, **kw)


# 1. Speed vs accuracy ------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
style(ax, "both")
base = allrows[allrows.family == "YOLO26"]
ax.plot(base.inference_ms, base.mAP50_95, color=FAMILY_COLOR["YOLO26"], lw=2, zorder=2)
for n, r in allrows.iterrows():
    ax.scatter(r.inference_ms, r.mAP50_95, s=90, color=FAMILY_COLOR[r.family],
               edgecolor="white", linewidth=2, zorder=3)
    dx, ha = (8, "left")
    dy = {"YOLO26-n": -20, "YOLO26-s": 20, "YOLO26-m": -22, "YOLO26-L": -22,
          "YOLO26-L + DINOv3": 20}.get(n, 0)
    if n in ("YOLO26-m", "YOLO26-L"):
        dx, ha = (0, "center")
    ax.annotate(f"{n}\n{r.mAP50_95:.3f} @ {r.inference_ms:.1f} ms", (r.inference_ms, r.mAP50_95),
                xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                fontsize=8.5, color=TEXT)
ax.set_xlabel("Inference time per image (ms) — lower is better")
ax.set_ylabel("mAP50-95 (class-aware)")
ax.set_xlim(0, 62)
ax.set_ylim(0.39, 0.58)
ax.set_title("Accuracy vs. speed on UA-DETRAC test (11,268 images)", loc="left")
family_legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.06))
fig.savefig(FIG / "speed_vs_accuracy.png")
plt.close(fig)

# 2. mAP small multiples ---------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=False)
for ax, (col, title) in zip(axes, [("mAP50", "mAP50"), ("mAP70", "mAP70"), ("mAP50_95", "mAP50-95")]):
    style(ax, "x")
    y = np.arange(len(names))[::-1]
    vals = allrows[col].values
    ax.barh(y, vals, color=colors, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(short if ax is axes[0] else [])
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_title(title, loc="left")
fig.suptitle("Class-aware mAP by model", x=0.01, ha="left", fontweight="bold", color=TEXT)
family_legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
fig.savefig(FIG / "map_by_model.png")
plt.close(fig)

# 3. Precision / recall -----------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, col in zip(axes, ["precision", "recall"]):
    style(ax, "x")
    y = np.arange(len(names))[::-1]
    vals = allrows[col].values
    ax.barh(y, vals, color=colors, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(short if ax is axes[0] else [])
    ax.set_xlim(0, 1.0)
    ax.set_title(col.capitalize(), loc="left")
fig.suptitle("Precision and recall (class-aware)", x=0.01, ha="left", fontweight="bold", color=TEXT)
family_legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
fig.savefig(FIG / "precision_recall.png")
plt.close(fig)

# 4. Weather heatmap ---------------------------------------------------------
w = df[df.subset.isin(WEATHER)].pivot(index="model", columns="subset", values="mAP50_95")
w = w.loc[names, WEATHER]
fig, ax = plt.subplots(figsize=(8, 4.4))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
im = ax.imshow(w.values, cmap=cmap, vmin=0.30, vmax=0.70, aspect="auto")
for i in range(w.shape[0]):
    for j in range(w.shape[1]):
        v = w.values[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                color="white" if v > 0.52 else TEXT)
ax.set_xticks(range(len(WEATHER)))
ax.set_xticklabels([s.capitalize() for s in WEATHER])
ax.set_yticks(range(len(names)))
ax.set_yticklabels(short)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.outline.set_visible(False)
cb.set_label("mAP50-95")
ax.set_title("mAP50-95 by weather condition", loc="left")
fig.savefig(FIG / "weather_map50_95.png")
plt.close(fig)

# 5. Classification gap (dumbbell) ------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.4))
style(ax, "x")
y = np.arange(len(names))[::-1]
for yi, (n, r) in zip(y, allrows.iterrows()):
    c = FAMILY_COLOR[r.family]
    ax.plot([r.mAP50_95, r.AP50_95_agnostic], [yi, yi], color=GRID, lw=3, zorder=1)
    ax.scatter(r.AP50_95_agnostic, yi, s=80, facecolor="white", edgecolor=c, linewidth=2, zorder=3)
    ax.scatter(r.mAP50_95, yi, s=80, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    gap = r.AP50_95_agnostic - r.mAP50_95
    ax.text(r.AP50_95_agnostic + 0.008, yi, f"gap {gap * 100:.1f} pts", va="center",
            fontsize=8.5, color=TEXT2)
ax.set_yticks(y)
ax.set_yticklabels(short)
ax.set_xlim(0.38, 0.71)
ax.set_xlabel("AP50-95")
ax.set_title("Detection vs. classification: class-agnostic (○) vs class-aware (●)", loc="left")
fig.savefig(FIG / "classification_gap.png")
plt.close(fig)

# Markdown tables ------------------------------------------------------------
def md_table(frame, cols, fmt="{:.3f}"):
    head = "| Model | " + " | ".join(c for c, _ in cols) + " |"
    sep = "|---|" + "---:|" * len(cols)
    rows = []
    for n, r in frame.iterrows():
        cells = []
        for _, key in cols:
            v = r[key]
            best = frame[key].min() if key == "inference_ms" else frame[key].max()
            s = f"{v:.1f}" if key == "inference_ms" else fmt.format(v)
            cells.append(f"**{s}**" if v == best else s)
        rows.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *rows])

out = ["## Overall (class-aware)\n",
       md_table(allrows, [("mAP50", "mAP50"), ("mAP70", "mAP70"), ("mAP50-95", "mAP50_95"),
                          ("Precision", "precision"), ("Recall", "recall"),
                          ("Inference (ms)", "inference_ms")]),
       "\n\n## Class-agnostic (vehicle vs. background)\n",
       md_table(allrows, [("AP50", "AP50_agnostic"), ("AP70", "AP70_agnostic"),
                          ("AP50-95", "AP50_95_agnostic")]),
       "\n\n## mAP50-95 by weather\n",
       md_table(w, [(s.capitalize(), s) for s in WEATHER])]
(ROOT / "tables.md").write_text("\n".join(out) + "\n")
print((ROOT / "tables.md").read_text())
