"""Publication-quality remakes of the two schematic paper figures.

Regenerates `fid_convergence` and `memory_profile` as vector PDFs that match the
typographic style of `loss_dense_vs_mmoe.pdf` (big fonts, no chart title, clean
spines, Type42 embedded fonts). Colour is colourblind-safe (Okabe-Ito based) and
was validated with the dataviz palette checker; MMOE is the coral-red highlight
used across the paper's figures, and every FID line carries a distinct marker as a
secondary (non-colour) encoding.

Data are the final measured values that appear in the manuscript:
  - FID convergence  -> Table `tab:main-imagenet256` (XL/2, 50-step ODE, cfg 1.5, 50k).
  - Memory profile   -> Fig `fig:memory-profile` (per-XL/2-block activation memory, MB).

Usage (any env with matplotlib):
    python plot_paper_figures.py --out manuscript/figures/generated
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------- #
# Shared style (mirrors plot_training_curves.py::paper_broken_fig)
# --------------------------------------------------------------------------- #
PAPER_RED = "#FF5A5F"   # MMOE highlight, shared with loss_dense_vs_mmoe.pdf


def _style():
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 140,
        "axes.linewidth": 1.2, "font.size": 13,
        "font.family": "sans-serif",
    })


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print("saved", p)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 1: FID convergence (6 XL/2 variants over training)
# --------------------------------------------------------------------------- #
STEPS = [200, 300, 400]  # thousands
# (label, colour, marker, [FID @200k, 300k, 400k]) in modernization order.
FID_SERIES = [
    ("Dense SiT",    "#3A3A3A", "o", [9.80, 6.50, 5.20]),  # neutral baseline
    ("Standard MoE", "#E69F00", "s", [9.14, 6.00, 4.65]),
    ("SMOE",         "#56B4E9", "^", [9.01, 5.91, 4.62]),
    ("MoE++",        "#CC79A7", "D", [8.53, 5.63, 4.64]),
    ("AMOE",         "#0072B2", "v", [7.13, 4.74, 3.85]),
    ("MMOE",         PAPER_RED, "o", [6.88, 4.54, 3.75]),  # highlight
]


def fig_fid(out):
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for label, color, marker, ys in FID_SERIES:
        is_mmoe = label == "MMOE"
        ax.plot(STEPS, ys, color=color, marker=marker,
                lw=3.4 if is_mmoe else 2.2,
                markersize=11 if is_mmoe else 8,
                markeredgecolor="white", markeredgewidth=1.0,
                alpha=0.98, zorder=5 if is_mmoe else 3, label=label,
                clip_on=False)
    ax.set_xlim(190, 410)
    ax.set_ylim(3.3, 10.3)
    ax.set_xticks(STEPS)
    ax.set_xlabel("Training Steps (K)", fontsize=20, labelpad=8)
    ax.set_ylabel("FID", fontsize=20, labelpad=6)
    ax.tick_params(axis="both", labelsize=15, length=6, width=1.2)
    ax.grid(True, axis="y", alpha=0.25, lw=0.7)
    _despine(ax)
    # legend inside the empty upper-right region, modernization order
    ax.legend(fontsize=13, loc="upper right", frameon=True, framealpha=0.92,
              edgecolor="0.85", handlelength=1.8, labelspacing=0.4, borderpad=0.6)
    fig.tight_layout()
    _save(fig, out, "fid_convergence")


# --------------------------------------------------------------------------- #
# Figure 2: per-block activation memory (AMOE vs MMOE, forward/backward)
# --------------------------------------------------------------------------- #
MEM = {  # MB, from fig:memory-profile
    "Forward":  {"AMOE": 988,  "MMOE": 787},
    "Backward": {"AMOE": 1203, "MMOE": 823},
}
AMOE_GRAY = "#8C8C8C"


def fig_memory(out):
    _style()
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    groups = ["Forward", "Backward"]
    x = range(len(groups))
    w = 0.34
    for i, g in enumerate(groups):
        a, m = MEM[g]["AMOE"], MEM[g]["MMOE"]
        ba = ax.bar(i - w / 2, a, w, color=AMOE_GRAY, zorder=3,
                    label="AMOE" if i == 0 else None)
        bm = ax.bar(i + w / 2, m, w, color=PAPER_RED, zorder=3,
                    label="MMOE" if i == 0 else None)
        for b, v in ((ba, a), (bm, m)):
            ax.annotate(f"{v}", (b[0].get_x() + w / 2, v), ha="center", va="bottom",
                        fontsize=14, fontweight="bold", xytext=(0, 3),
                        textcoords="offset points")
        # reduction callout above the pair
        drop = round((1 - m / a) * 100)
        ytop = max(a, m)
        ax.annotate(f"$-{drop}\\%$", (i, ytop + 120), ha="center", va="bottom",
                    fontsize=16, fontweight="bold", color=PAPER_RED)
        ax.annotate("", (i + w / 2, m + 60), (i - w / 2, a + 60),
                    arrowprops=dict(arrowstyle="->", color=PAPER_RED, lw=1.8,
                                    connectionstyle="arc3,rad=-0.25"))
    ax.set_xticks(list(x))
    ax.set_xticklabels(["Forward pass", "Backward pass"], fontsize=17)
    ax.set_ylabel("Activation memory (MB)", fontsize=19, labelpad=6)
    ax.set_ylim(0, 1500)
    ax.tick_params(axis="y", labelsize=14, length=6, width=1.2)
    ax.tick_params(axis="x", length=0)
    ax.grid(True, axis="y", alpha=0.25, lw=0.7)
    _despine(ax)
    handles = [Line2D([0], [0], marker="s", ls="none", markersize=13,
                      markerfacecolor=AMOE_GRAY, markeredgecolor="white", label="AMOE"),
               Line2D([0], [0], marker="s", ls="none", markersize=13,
                      markerfacecolor=PAPER_RED, markeredgecolor="white", label="MMOE")]
    ax.legend(handles=handles, fontsize=14, loc="upper left", frameon=True,
              framealpha=0.92, edgecolor="0.85", handletextpad=0.4, borderpad=0.6)
    fig.tight_layout()
    _save(fig, out, "memory_profile")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="manuscript/figures")
    args = ap.parse_args()
    fig_fid(args.out)
    fig_memory(args.out)


if __name__ == "__main__":
    main()
