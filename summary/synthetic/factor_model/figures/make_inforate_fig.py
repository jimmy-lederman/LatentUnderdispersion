#!/usr/bin/env python3
"""Figure 7: Section 6.3 information rate.

Usage: python3 make_inforate_fig.py [--no-draft]
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "results_stair.csv")
DRAFT_FIGS = os.path.join(HERE, "..", "..", "..", "..", "draft", "figures")
DRAFT_NAME = "factor_inforate.pdf"

FIGW, FIGH = 14.6, 4.35
LINEWIDTH_IN = 462.27 / 72.27
SCALE = LINEWIDTH_IN / FIGW

GAP_FRAC    = 0.45    # clearance between model labels, as a fraction of a line
MIN_TICKS   = 3       # round value-axis ticks per panel
VTICK_MULT  = 0.78    # value ticks, relative to the model names
TITLE_MULT  = 1.15
XLAB_PAD_PT = 5.0     # gap from the lowest tick label to the axis label

AXIS_LW  = 1.9        # spines        -> 0.83pt printed
TICK_LW  = 1.9        # tick marks    -> 0.83pt
TICK_LEN = 7.0        # tick length   -> 3.07pt
BAR_LW   = 1.8        # error bar     -> 0.79pt
MARK_MS  = 7.0        # dot diameter  -> 3.07pt
CAP_SIZE = 3.2        # cap half-width, deliberately under the marker: at equal
LINE_POS, NSPAN = 0.90, 4
LADDER = [.005, .01, .015, .02, .025, .03, .04, .05, .06, .08, .1,
          .125, .15, .2, .25, .3, .4, .5, .75, 1., 1.5, 2.]

mpl.rcParams["mathtext.fontset"] = "cm"
mpl.rcParams["font.family"] = "serif"
mpl.rcParams["axes.linewidth"] = AXIS_LW

DATASETS = [("GC",      r"GC  ($\mathbb{D}[Y]\approx.33$)"),
            ("CMP",     r"CMP  ($\mathbb{D}[Y]\approx.5$)"),
            ("Poisson", r"Poisson  ($\mathbb{D}[Y]=1$)"),
            ("NB",      r"NB  ($\mathbb{D}[Y]=4$)")]

MODELS = [("poisson",      "Poisson",            "parent"),
          ("nb",           "NB",                 "parent"),
          ("medpois",      "MedPois",            "orderstat"),
          ("mednb",        "MedNB",              "orderstat"),
          ("star_id",      r"STAR-G-$x$",        "starg"),
          ("star_sqrt",    r"STAR-G-$\sqrt{x}$", "starg"),
          ("starnnf_id",   r"STAR-NN-$x$",       "starnn"),
          ("starnnf_sqrt", r"STAR-NN-$\sqrt{x}$", "starnn")]

STARG_AMBER = False
COLOR = {"parent": "#999999", "orderstat": "#0072B2",
         "starg": "#E69F00" if STARG_AMBER else "#D55E00",
         "starnn": "#B2182B"}

XLAB = r"$\overline{\mathrm{LPPD}}$"


def load():
    d = pd.read_csv(CSV)
    piv = d.pivot_table(index=["dataset", "seed"], columns="model",
                        values="inforate")
    n = d.groupby(["dataset", "model"]).size()
    if n.min() != n.max():
        print(f"WARNING: uneven replicates, {n.min()}-{n.max()} per cell")
    return piv, n.min()


def geometry(piv, ds):
    sub = piv.loc[ds]
    ref = sub.mean().max()                       # higher LPPD is better
    stats = {k: (sub[k].mean(), 2.0 * sub[k].std(ddof=1) / np.sqrt(sub[k].count()))
             for k, _, _ in MODELS}
    lo_need = ref - min(m - h for m, h in stats.values())
    hi_need = max(m + h for m, h in stats.values()) - ref
    for s in LADDER:
        below = NSPAN * s
        if below >= lo_need * 1.02 and \
           below * (1.0 / LINE_POS - 1.0) >= hi_need * 1.05:
            break
    else:
        raise RuntimeError(f"no step on the ladder fits {ds}")
    return stats, ref, (ref - below, ref - below + below / LINE_POS)


def _decimals(step):
    """Digits needed to print step exactly. Deriving this from -log10(step)
    gets 2.5-style steps wrong (returns 0, printing -3.5 as -4)."""
    for dd in range(7):
        if abs(step * 10 ** dd - round(step * 10 ** dd)) < 1e-9:
            return dd
    return 3


def round_ticks(lo, hi, min_ticks=MIN_TICKS):
    """Largest round step still placing at least min_ticks inside the panel.
    Choosing a step from a target COUNT rounded up on the narrow panels and
    left only two ticks."""
    cands = sorted({m * 10.0 ** k for k in range(-4, 2)
                    for m in (1., 2., 2.5, 5.)}, reverse=True)
    for step in cands:
        ticks = [j * step for j in range(int(np.ceil(lo / step)),
                                         int(np.floor(hi / step)) + 1)]
        if len(ticks) >= min_ticks:
            return ticks, _decimals(step)
    raise RuntimeError(f"no step gives {min_ticks} ticks in [{lo}, {hi}]")


POS = list(range(len(MODELS), 0, -1))            # table order, top to bottom


def build(piv, fs):
    fs_t = fs * TITLE_MULT
    fig, axes = plt.subplots(1, 4, figsize=(FIGW, FIGH), sharey=True)
    for ax, (ds, head) in zip(axes, DATASETS):
        stats, ref, (lo, hi) = geometry(piv, ds)
        ax.set_xlim(lo, hi)
        ticks, dec = round_ticks(lo, hi)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter(f"%.{dec}f"))
        for p, (key, _, fam) in zip(POS, MODELS):
            m, hw = stats[key]
            c = COLOR[fam]
            ax.errorbar(m, p, xerr=hw, color=c, lw=BAR_LW, capsize=CAP_SIZE,
                        capthick=BAR_LW * 0.8, zorder=3)
            ax.plot(m, p, marker="o", ms=MARK_MS, zorder=4, mec=c,
                    mew=BAR_LW, mfc=c)
        ax.set_yticks(POS)
        ax.set_ylim(0.4, len(MODELS) + 0.6)
        ax.set_box_aspect(1)                     # the axes BOX is square
        ax.set_title(head, fontsize=fs_t, pad=6)
        ax.tick_params(axis="x", labelsize=fs * VTICK_MULT,
                       width=TICK_LW, length=TICK_LEN)
        ax.tick_params(axis="y", labelsize=fs, width=TICK_LW, length=TICK_LEN)
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    axes[0].set_yticks(POS)
    axes[0].set_yticklabels([l for _, l, _ in MODELS], fontsize=fs)

    lab = fig.supxlabel(XLAB, fontsize=fs_t)
    fig.tight_layout(rect=(0, 0.02, 1, 1.0))
    fig.subplots_adjust(wspace=0.10)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    y0 = min(t.get_window_extent(renderer=r).y0
             for ax in axes for t in ax.get_xticklabels() if t.get_text())
    lab.set_y((y0 - XLAB_PAD_PT * fig.dpi / 72.0) / (FIGH * fig.dpi))
    lab.set_verticalalignment("top")
    lab.set_x(0.5 * (axes[0].get_position().x0 + axes[-1].get_position().x1))
    return fig, axes


def headroom(fig, ax, fs):
    """Rows are upright, so clearance is the row pitch less the line height --
    no sin(theta) term, which is the point of putting models on the y axis."""
    r = fig.canvas.get_renderer()
    ys = ax.transData.transform([(0, p) for p in POS])[:, 1]
    pitch = abs(np.diff(ys).mean())
    t = ax.text(0.5, 0.5, max((l for _, l, _ in MODELS), key=len),
                fontsize=fs, transform=ax.transAxes)
    h = t.get_window_extent(renderer=r).height
    t.remove()
    return pitch, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-draft", action="store_true",
                    help="write only beside this script, skip the draft copy")
    # Same columns, same sign convention, so only the path changes.
    ap.add_argument("--csv", default=None,
                    help="packed per-cell CSV to read instead of results_stair.csv")
    ap.add_argument("--out", default=None, help="output stem")
    a = ap.parse_args()
    global CSV
    if a.csv:
        CSV = a.csv if os.path.isabs(a.csv) else os.path.join(os.getcwd(), a.csv)

    piv, nrep = load()
    print(f"{nrep} datasets per (DGP, model)")

    REF = 12.0
    fig, axes = build(piv, REF)
    pitch, h = headroom(fig, axes[0], REF)
    fs = REF * pitch / (h * (1.0 + GAP_FRAC))
    plt.close(fig)

    fig, axes = build(piv, fs)
    pitch, h = headroom(fig, axes[0], fs)
    print(f"model labels {fs:.1f}pt -> {fs * SCALE:.1f}pt printed; "
          f"row clearance {(pitch - h) / h:.0%} of a line "
          f"({'CLEAR' if pitch > h else 'COLLIDES'})")
    print(f"title {fs * TITLE_MULT:.1f}pt -> {fs * TITLE_MULT * SCALE:.1f}pt; "
          f"value ticks {fs * VTICK_MULT:.1f}pt -> {fs * VTICK_MULT * SCALE:.1f}pt")

    r = fig.canvas.get_renderer()
    for ax, (ds, _) in zip(axes, DATASETS):
        bb = sorted((t.get_window_extent(renderer=r)
                     for t in ax.get_xticklabels() if t.get_text()),
                    key=lambda b: b.x0)
        gaps = [bb[i + 1].x0 - bb[i].x1 for i in range(len(bb) - 1)]
        print(f"  {ds:<8} {len(bb)} ticks, tightest gap "
              f"{min(gaps):+.1f}px" if gaps else f"  {ds:<8} {len(bb)} ticks")

    stem = a.out or os.path.join(HERE, "inforate_dots")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
    print(f"wrote {stem}.{{pdf,png}}")

    if not a.no_draft:
        dest = os.path.normpath(os.path.join(DRAFT_FIGS, DRAFT_NAME))
        if not os.path.isdir(os.path.dirname(dest)):
            raise SystemExit(f"draft figures dir not found: {dest}")
        shutil.copyfile(stem + ".pdf", dest)
        print(f"  -> draft/figures/{DRAFT_NAME}")


if __name__ == "__main__":
    main()
