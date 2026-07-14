"""Compare the 7 XL/2 training runs under logs/ in a single figure.

Reads TensorBoard event files, robustly merges multi-file resume runs, removes the
MoE load-balancing term from the runs that logged it, and plots the (smoothed)
training-loss curves of all runs together for a fair comparison.

Gotchas handled (all revealed by --print-diagnostics; see the printed run table):
- Multi-file resumes with OVERLAPPING steps (0512): the stream is split into
  segments at backward step jumps; a later segment (the resumed run) overwrites the
  earlier one on the overlap.
- Two DIFFERENT models logged into one folder (0523): the earlier event file is the
  MoE++ baseline, the later one is MMOE. They are split into two curves by event file,
  not merged (see the RUNS table).
- MANY loss points per step from gradient accumulation (0601): collapsed to one mean
  value per step within each segment before merging.
- Empty / cross-machine event files (0601): empty files contribute nothing; the three
  machines' segments are stitched in wall-time order.
- aux_loss confound: train_dit.py logs `loss = denoising + 0.01*aux` for MoE/SMoE/
  AMOE but pure `denoising` for dense/MoE++/ASMOE. We subtract 0.01*aux (logged
  separately) so all curves are the SAME quantity (pure denoising loss).
- Mixed resolution: 0601 and 0701 are 512 (the rest 256). 512 loss is on a different
  scale and is NOT comparable to 256; those runs are drawn dashed and flagged.

Usage (conda env `av`):
    python plot_training_curves.py --logdir logs --out figs
Re-runs after the first are instant (curves are cached in figs/curves_cache.npz).
"""
import argparse
import logging
import os
from dataclasses import dataclass

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
# Silence TensorBoard's noisy directory-watcher / font-subsetting chatter.
for noisy in ("tensorboard", "matplotlib", "fontTools"):
    logging.getLogger(noisy).setLevel(logging.ERROR)
logger = logging.getLogger("plot_curves")

AUX_COEFF = 0.01  # train_dit.py default --aux_loss_coeff (folded into logged loss)


@dataclass
class Run:
    folder: str
    label: str              # legend label (no resolution suffix; added at plot time)
    color: str              # Okabe-Ito colorblind-safe palette
    resolution: int         # 256 or 512
    event_file: str = None  # if set, read only this file (folders that hold >1 run)
    key: str = None         # unique id / cache key; defaults to folder

    def __post_init__(self):
        if self.key is None:
            self.key = self.folder

    def path(self, logdir):
        base = os.path.join(logdir, self.folder)
        return os.path.join(base, self.event_file) if self.event_file else base


# Paper naming (per author). The `0523_sit++_xl2` folder holds TWO full 256-res runs
# logged 3 days apart into the same dir: the earlier one (model SiT-MoE++-XL/2) is the
# MoE++ baseline, the later one (model SiT-ASMOE-XL/2) is MMOE. We split them by event
# file. MMOE = 0523's later run (256) + 0601 (512); the code names MoE++/ASMOE are old.
# Colour encodes the METHOD; line style (set at plot time) encodes resolution.
_E1 = "events.out.tfevents.1779212207.lgsl-a4-5f01-m1-4-h100gpu34.21711.0"  # MoE++
_E2 = "events.out.tfevents.1779472373.lgsl-a4-5f01-m1-4-h100gpu34.11633.0"  # MMOE
RUNS = [
    Run("0516_sit_xl2",       "SiT-XL/2 (dense)",  "#000000", 256),
    Run("0523_sit++_xl2",     "SiT-MoE++-XL/2",    "#CC79A7", 256, event_file=_E1, key="0523_moepp"),
    Run("0523_sit++_xl2",     "SiT-MMOE-XL/2",     "#009E73", 256, event_file=_E2, key="0523_mmoe"),
    Run("0509_sit_smoe_xl2",  "SiT-SMoE-XL/2",     "#56B4E9", 256),
    Run("0512_sit_moe_xl2",   "SiT-MoE-XL/2",      "#E69F00", 256),
    Run("0602_amoe_xl2",      "SiT-AMOE-XL/2",     "#D55E00", 256),
    Run("0601_mmoe_xl2_512",  "SiT-MMOE-XL/2",     "#009E73", 512),
    Run("0701_sit_xl2_512",   "SiT-XL/2 (dense)",  "#000000", 512),
]


# --------------------------------------------------------------------------- #
# Data loading + robust merge
# --------------------------------------------------------------------------- #
def _raw_scalars(folder, tag):
    ea = EventAccumulator(folder, size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return None
    ev = ea.Scalars(tag)
    steps = np.fromiter((e.step for e in ev), dtype=np.int64, count=len(ev))
    vals = np.fromiter((e.value for e in ev), dtype=np.float64, count=len(ev))
    return steps, vals


def _split_segments(steps):
    """Index ranges split at backward step jumps (resume / re-run boundaries)."""
    if len(steps) == 0:
        return []
    breaks = np.where(np.diff(steps) < 0)[0] + 1
    bounds = [0, *breaks.tolist(), len(steps)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _per_step_mean(steps, vals):
    """Collapse duplicate steps (grad-accum) to one mean value per step."""
    order = np.argsort(steps, kind="stable")
    s, v = steps[order], vals[order]
    uniq, idx = np.unique(s, return_index=True)
    sums = np.add.reduceat(v, idx)
    counts = np.diff(np.append(idx, len(s)))
    return uniq, sums / counts


def merged_series(folder, tag):
    """Clean per-step series for `tag`. Returns (steps, values, seg_info)."""
    raw = _raw_scalars(folder, tag)
    if raw is None:
        return None, None, []
    steps, vals = raw
    merged, seg_info = {}, []
    for (a, b) in _split_segments(steps):
        seg_s, seg_v = _per_step_mean(steps[a:b], vals[a:b])
        if len(seg_s) == 0:
            continue
        seg_info.append((int(seg_s.min()), int(seg_s.max()), len(seg_s)))
        merged.update(zip(seg_s.tolist(), seg_v.tolist()))
    if not merged:
        return None, None, []
    out_steps = np.array(sorted(merged), dtype=np.int64)
    out_vals = np.array([merged[s] for s in out_steps], dtype=np.float64)
    return out_steps, out_vals, seg_info


# --------------------------------------------------------------------------- #
# Smoothing / downsampling
# --------------------------------------------------------------------------- #
def ema(vals, window):
    """TensorBoard-style debiased EMA with ~`window`-step memory."""
    weight = 1.0 - 1.0 / max(window, 1.0)
    out = np.empty_like(vals, dtype=np.float64)
    last, debias = 0.0, 0.0
    for i, v in enumerate(vals):
        last = last * weight + (1 - weight) * v
        debias = debias * weight + (1 - weight)
        out[i] = last / debias
    return out


def downsample(steps, vals, n=3000):
    if len(steps) <= n:
        return steps, vals
    idx = np.unique(np.linspace(0, len(steps) - 1, n).round().astype(int))
    return steps[idx], vals[idx]


# --------------------------------------------------------------------------- #
# Load all runs (with on-disk cache of the merged arrays)
# --------------------------------------------------------------------------- #
def load_all(logdir, cache, use_cache):
    data = {}
    if use_cache and os.path.exists(cache):
        logger.info("Loading cached curves from %s", cache)
        data = np.load(cache, allow_pickle=True)["data"].item()
    for run in RUNS:
        if run.key not in data:
            path = run.path(logdir)
            logger.info("Reading %s ...", run.key)
            steps, loss, seg = merged_series(path, "loss")
            if steps is None:
                logger.warning("  no loss in %s, skipping", run.key)
                continue
            _, gnorm, _ = merged_series(path, "grad_norm")
            aux_s, aux_v, _ = merged_series(path, "aux_loss")
            aux_aligned = None
            if aux_v is not None and np.array_equal(aux_s, steps):
                aux_aligned = aux_v
            elif aux_v is not None:  # rare: reindex aux onto loss steps
                aux_aligned = np.interp(steps, aux_s, aux_v)
            data[run.key] = dict(steps=steps, loss=loss, seg=seg,
                                 grad_norm=gnorm, aux=aux_aligned)
    if use_cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        np.savez(cache, data=np.array(data, dtype=object))
        logger.info("Cached curves to %s", cache)
    # denoising-only loss = logged loss minus the folded-in aux term
    for d in data.values():
        d["denoise"] = d["loss"] - AUX_COEFF * d["aux"] if d.get("aux") is not None else d["loss"]
    return data


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_summary(data):
    ckpts = [100_000, 200_000, 300_000, 400_000, 500_000]

    def at(steps, vals, c):
        if c > steps.max():
            return None
        return float(vals[min(int(np.searchsorted(steps, c)), len(steps) - 1)])

    print("\n" + "=" * 112)
    print("DENOISING-LOSS COMPARISON  (aux load-balancing term removed; lightly smoothed at each checkpoint)")
    print("=" * 112)
    print(f"{'model':22s}{'res':>5s}{'final':>9s}" + "".join(f"{f'@{c//1000}k':>9s}" for c in ckpts)
          + f"{'aux(0.01x)':>12s}")
    print("-" * 112)
    for run in RUNS:
        d = data.get(run.key)
        if d is None:
            continue
        steps, sm = d["steps"], ema(d["denoise"], 500)
        row = f"{run.label:22s}{run.resolution:>5d}{int(steps.max()):>9d}"
        for c in ckpts:
            v = at(steps, sm, c)
            row += f"{v:>9.4f}" if v is not None else f"{'—':>9s}"
        if d.get("aux") is not None:
            row += f"{AUX_COEFF * float(ema(d['aux'], 500)[-1]):>12.4f}"
        else:
            row += f"{'—':>12s}"
        print(row)
    print("-" * 112)
    print("Segments (start, end, n_unique_steps) per folder — reveals resumes/re-runs:")
    for run in RUNS:
        d = data.get(run.key)
        if d is not None:
            print(f"  {run.label:22s}({run.resolution}) {d['seg']}")
    print("Caveats: 512-res loss (MMOE, dense-512) is on a different scale, NOT comparable to 256.")
    print("         Training loss is not FID; treat rankings as optimization behavior, not sample quality.")
    print("=" * 112 + "\n")


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def make_figure(data, out, smooth_steps, lo=50_000, hi=400_000):
    """Single-panel denoising-loss comparison of all runs, windowed to [lo, hi]
    with a y-range auto-zoomed to that window so the between-model gaps are legible."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 11, "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 130,
    })
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ymins, ymaxs = [], []
    for run in RUNS:
        d = data.get(run.key)
        if d is None:
            continue
        st = d["steps"]
        upto = st <= hi
        # EMA over the run from the start (warm), then display only the [lo, hi] window
        sm = ema(d["denoise"][upto], smooth_steps)
        st_hi = st[upto]
        sel = st_hi >= lo
        if not sel.any():
            continue
        ls = "-" if run.resolution == 256 else "--"
        s, v = downsample(st_hi[sel], sm[sel], 3000)
        ax.plot(s, v, color=run.color, lw=1.9, ls=ls, alpha=0.95,
                label=f"{run.label} ({run.resolution})")
        ymins.append(sm[sel].min()); ymaxs.append(sm[sel].max())

    ylo, yhi = min(ymins), max(ymaxs); pad = 0.04 * (yhi - ylo)
    ax.set_xlim(lo, hi * 1.004); ax.set_ylim(ylo - pad, yhi + pad)
    ax.set_xlabel("training step"); ax.set_ylabel("denoising loss (aux removed)")
    ax.set_title(f"SiT-XL/2 variants: denoising loss ({lo//1000}k–{hi//1000}k)")
    ax.grid(True, alpha=0.25, lw=0.6)

    leg = ax.legend(fontsize=9, loc="upper right", framealpha=0.92)
    note = [Line2D([0], [0], color="0.35", ls="-", lw=1.6, label="256 res"),
            Line2D([0], [0], color="0.35", ls="--", lw=1.6, label="512 res (loss scale differs)")]
    ax.add_artist(leg)
    ax.legend(handles=note, loc="lower left", fontsize=8, framealpha=0.92)

    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(out, f"loss_comparison.{ext}")
        fig.savefig(p, bbox_inches="tight")
        logger.info("Saved %s", p)


def make_256_figures(data, out, smooth_steps, upto=400_000):
    """Clean single-metric figures for the five 256-res variants, truncated to
    `upto` steps so all runs cover the same range (AMOE only reaches 400k).
    One figure each for denoising loss, grad_norm, and aux_loss."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 11, "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 130,
    })
    runs256 = [r for r in RUNS if r.resolution == 256]
    os.makedirs(out, exist_ok=True)

    def save(fig, name):
        for ext in ("png", "pdf"):
            p = os.path.join(out, f"{name}.{ext}")
            fig.savefig(p, bbox_inches="tight")
            logger.info("Saved %s", p)
        plt.close(fig)

    from matplotlib.lines import Line2D
    hi = upto   # common upper bound

    # ---- denoising loss (256 variants). lo=50k -> linear zoom on the tail;
    #      lo=0 -> log-y so the full descent stays legible. ----
    def loss256_fig(lo, name, ylog=False, ylim=None):
        fig, ax = plt.subplots(figsize=(8.5, 5.6))
        ymins, ymaxs = [], []
        for run in runs256:
            d = data.get(run.key)
            if d is None:
                continue
            st = d["steps"]; upto_m = st <= hi
            sm = ema(d["denoise"][upto_m], smooth_steps)   # EMA from start -> warm
            st_hi = st[upto_m]; sel = st_hi >= lo
            if not sel.any():
                continue
            s, v = downsample(st_hi[sel], sm[sel], 3000)
            # clean view: smoothed lines only (per-step loss noise ~±0.03 dwarfs the
            # ~0.005 between-model gaps and would clutter the panel)
            ax.plot(s, v, color=run.color, lw=1.9, alpha=0.95, label=run.label, zorder=3)
            ymins.append(sm[sel].min()); ymaxs.append(sm[sel].max())
        ax.set_xlim(lo, hi * 1.004)
        if ylim is not None:                       # caller-fixed linear window
            ax.set_ylim(*ylim)
        elif ylog:
            ax.set_yscale("log"); ax.set_ylim(min(ymins) * 0.985, max(ymaxs) * 1.015)
        else:
            ylo, yhi = min(ymins), max(ymaxs); pad = 0.04 * (yhi - ylo)
            ax.set_ylim(ylo - pad, yhi + pad)
        ax.set_xlabel("training step")
        ax.set_ylabel("denoising loss (aux removed" + (", log scale)" if ylog else ")"))
        ax.set_title(f"SiT-XL/2 variants @ 256×256: denoising loss ({lo//1000}k–{hi//1000}k)")
        ax.grid(True, which="both", alpha=0.25, lw=0.6)
        ax.legend(fontsize=9.5, loc="upper right", framealpha=0.92)
        save(fig, name)

    loss256_fig(50_000, "loss_256_400k", ylog=False)
    loss256_fig(0, "loss_256_0_400k", ylog=True)
    loss256_fig(0, "loss_256_0_400k_y074-078", ylog=False, ylim=(0.74, 0.78))

    # ---- grad_norm (non-finite fp16 spikes filtered). Grad-norm scale is comparable
    #      across resolution/batch (p50 ~0.10). All-runs (512 dashed) + 256-only. ----
    def grad_fig(runs, name, title, lo):
        fig, ax = plt.subplots(figsize=(8.5, 5.6))
        gmins, gmaxs = [], []
        for run in runs:
            d = data.get(run.key)
            if d is None or d.get("grad_norm") is None:
                continue
            st, gn = d["steps"], d["grad_norm"]
            m = (st <= hi) & np.isfinite(gn)
            sm = ema(gn[m], smooth_steps)
            st_m = st[m]; sel = st_m >= lo
            if not sel.any():
                continue
            ls = "-" if run.resolution == 256 else "--"
            s, v = downsample(st_m[sel], sm[sel], 3000)
            ax.plot(s, v, color=run.color, lw=1.9, ls=ls, alpha=0.95,
                    label=f"{run.label} ({run.resolution})")
            gmins.append(sm[sel].min()); gmaxs.append(sm[sel].max())
        ax.set_yscale("log")
        ax.set_xlim(lo, hi * 1.004); ax.set_ylim(min(gmins) * 0.93, max(gmaxs) * 1.07)
        ax.set_xlabel("training step"); ax.set_ylabel("grad norm (pre-clip, log scale)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.22, lw=0.5)
        leg = ax.legend(fontsize=8.5, loc="upper right", framealpha=0.92)
        if any(r.resolution == 512 for r in runs):   # res note only when mixed
            note = [Line2D([0], [0], color="0.35", ls="-", lw=1.6, label="256 res"),
                    Line2D([0], [0], color="0.35", ls="--", lw=1.6, label="512 res")]
            ax.add_artist(leg)
            ax.legend(handles=note, loc="lower left", fontsize=8, framealpha=0.92)
        save(fig, name)

    grad_fig(RUNS, "grad_norm_400k",
             f"SiT-XL/2 variants: gradient norm (50k–{hi//1000}k)", 50_000)
    grad_fig(runs256, "grad_norm_256_400k",
             f"SiT-XL/2 variants @ 256×256: gradient norm (50k–{hi//1000}k)", 50_000)
    grad_fig(runs256, "grad_norm_256_0_400k",
             f"SiT-XL/2 variants @ 256×256: gradient norm (0k–{hi//1000}k)", 0)


PAPER_RED = "#FF5A5F"   # light, vivid coral-red


def paper_broken_fig(data, out, smooth_steps, *, metric, ytop, yticks, ylabel, name,
                     hi=400_000):
    """Publication figure: SiT-XL/2 (black) vs MMOE-XL/2 (soft red) at 256, 0-400k.
    Broken y-axis: a 0 baseline strip, an axis break, then the zoomed [ytop] window.
    Big fonts, fixed ticks, no title, no top/right spines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 130,
        "axes.linewidth": 1.2,
    })
    curves = [("0516_sit_xl2", "SiT-XL/2",  "#000000"),
              ("0523_mmoe",    "MMOE-XL/2", PAPER_RED)]
    fig, (axT, axB) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 6),
        gridspec_kw={"height_ratios": [16, 1], "hspace": 0.05})

    for key, label, color in curves:
        d = data.get(key)
        if d is None:
            continue
        st = d["steps"]; y = d[metric]
        m = (st <= hi) & np.isfinite(y)
        sm = ema(y[m], smooth_steps)
        s, v = downsample(st[m], sm, 3000)
        axT.plot(s / 1000.0, v, color=color, lw=2.8, alpha=0.95, label=label)

    # top: zoomed data window; bottom: thin 0-baseline strip
    axT.set_ylim(*ytop); axT.set_yticks(yticks)
    axB.set_ylim(0, ytop[0] * 0.05); axB.set_yticks([0])
    axB.set_xlim(0, 400); axB.set_xticks([0, 100, 200, 300, 400])

    for ax in (axT, axB):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axT.spines["bottom"].set_visible(False)
    axT.tick_params(axis="x", bottom=False)
    axT.tick_params(axis="y", labelsize=16, length=6, width=1.2)
    axB.tick_params(axis="both", labelsize=16, length=6, width=1.2)

    # axis-break marks on the left spine
    dd = 0.6
    kw = dict(marker=[(-1, -dd), (1, dd)], markersize=11, linestyle="none",
              color="k", mec="k", mew=1.2, clip_on=False)
    axT.plot([0], [0], transform=axT.transAxes, **kw)
    axB.plot([0], [1], transform=axB.transAxes, **kw)

    axB.set_xlabel("Training Steps (K)", fontsize=22, labelpad=8)
    fig.supylabel(ylabel, fontsize=22, x=0.03)
    axT.legend(fontsize=18, frameon=False, loc="upper right", handlelength=1.6)
    axT.grid(True, alpha=0.25, lw=0.7)
    axB.grid(True, axis="x", alpha=0.25, lw=0.7)

    # Reserve a left margin so the rotated y-label clears the tick numbers;
    # tight_layout() does not account for the manually-positioned supylabel,
    # which otherwise lets the axes slide left until the label overlaps the ticks.
    fig.subplots_adjust(left=0.18, right=0.97, top=0.98, bottom=0.13, hspace=0.05)
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(out, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        logger.info("Saved %s", p)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--smooth-steps", type=int, default=2000,
                    help="EMA effective window in training steps")
    ap.add_argument("--cache", default="figs/curves_cache.npz")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    data = load_all(args.logdir, args.cache, use_cache=not args.no_cache)
    if not data:
        raise SystemExit("No curves loaded.")
    print_summary(data)
    make_figure(data, args.out, args.smooth_steps)
    make_256_figures(data, args.out, args.smooth_steps, upto=400_000)
    paper_broken_fig(data, args.out, args.smooth_steps, metric="denoise",
                     ytop=(0.75, 0.79), yticks=[0.75, 0.76, 0.77, 0.78, 0.79],
                     ylabel="Denoising Loss", name="loss_dense_vs_mmoe")
    paper_broken_fig(data, args.out, args.smooth_steps, metric="grad_norm",
                     ytop=(0.10, 0.14), yticks=[0.10, 0.11, 0.12, 0.13, 0.14],
                     ylabel="Gradient Norm", name="grad_norm_dense_vs_mmoe")


if __name__ == "__main__":
    main()
