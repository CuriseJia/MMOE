"""Qualitative comparison grid: 5 models x 6 ImageNet classes.

Rows follow the modernization path (top -> bottom): Dense SiT, SMOE, MoE++, AMOE,
MMOE. All images are cfg=4.0, 250-step ODE samples that share initial noise and
class labels, read from vis/<model>_cfg4_250_ode/<idx>.png. MMOE (our model) is
highlighted with a coral-red row label to match the paper's other figures.

Usage:
    python plot_qualitative_grid.py --vis vis --out manuscript/figures/generated
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

PAPER_RED = "#FF5A5F"

# (folder stem, display label) in modernization order.
MODELS = [
    ("sit",   "Dense SiT"),
    ("smoe",  "SMOE"),
    ("sit++", "MoE++"),
    ("amoe",  "AMOE"),
    ("mmoe",  "MMOE"),
]
# (sample index, ImageNet class name) per column.
COLS = [
    ("000014", "Rottweiler"),
    ("000050", "Balloon"),
    ("000057", "Volcano"),
    ("000060", "Meerkat"),
    ("000167", "Oscilloscope"),
]


def build(vis, out, name="qualitative_grid"):
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif"})
    nr, nc = len(MODELS), len(COLS)
    fig, axes = plt.subplots(nr, nc, figsize=(nc * 1.9, nr * 1.9),
                             gridspec_kw={"wspace": 0.035, "hspace": 0.035})
    for r, (folder, label) in enumerate(MODELS):
        is_ours = label == "MMOE"
        for c, (idx, cls) in enumerate(COLS):
            ax = axes[r, c]
            ax.imshow(Image.open(os.path.join(vis, f"{folder}_cfg4_250_ode", f"{idx}.png")))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cls, fontsize=16, pad=7)
            if c == 0:
                ax.set_ylabel(label, fontsize=16, rotation=0, ha="right", va="center",
                              labelpad=14, color=PAPER_RED if is_ours else "#000000",
                              fontweight="bold" if is_ours else "normal")
    fig.subplots_adjust(left=0.085, right=0.997, top=0.945, bottom=0.005)
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f"{name}.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    print("saved", p, "->", Image.open(p).size)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis", default="vis")
    ap.add_argument("--out", default="manuscript/figures")
    args = ap.parse_args()
    build(args.vis, args.out)


if __name__ == "__main__":
    main()
