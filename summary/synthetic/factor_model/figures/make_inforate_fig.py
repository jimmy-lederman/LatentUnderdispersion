#!/usr/bin/env python3
"""Build the Section 6.3 information-rate figure, the graphical replacement for
Table 1 (draft/tables/factor_inforate.tex).

Reads the same packed per-cell CSV that make_tables.py reads, so the figure and
the table cannot disagree:

    summary/synthetic/factor_model/results_stair.csv  (design C, the revision-2
                                                       staircase: 4 DGPs x 8
                                                       models x 250 datasets)

This defaulted to results_b.csv -- design B, the superseded November sweep --
while make_tables.py was reporting design C, so the invariant above was false:
the figure and Table 1 disagreed about which model wins on GC. Pass
--csv .../results_b.csv to rebuild the old one.

Writes, as make_tables.py does for the tabulars, both beside this script and
straight into the draft:

    figures/inforate_dots.{pdf,png}
    draft/figures/factor_inforate.pdf

Usage:  python3 make_inforate_fig.py [--no-draft]

-----------------------------------------------------------------------------
WHAT IS PLOTTED

The `inforate` column exactly as Julia writes it. Despite the name,
evaluateInfoRate() (helper/MatrixMF.jl) returns the mean held-out log
predictive density and does NOT negate, so that column already IS the average
LPPD: negative, HIGHER IS BETTER. The paper defines IR = -LPPD (Eq.
eq:inforate), so this axis is -IR. Nothing in this file negates anything --
the same sign convention make_tables.py documents, resolved the other way
because the figure reports LPPD directly rather than the paper's IR.

    dot   mean over the 250 datasets -- the statistic Table 1 prints
    bar   +/- 2 * sd / sqrt(250), the MARGINAL standard error

HOW THIS DIFFERS FROM TABLE 1, which matters for the caption and for
D_sectionSimulation.tex:

  * Table 1 reports PAIRED information gain against each column's best model.
    This figure reports RAW average LPPD. The absolute scale is visible here
    and was confined to the table's last row.
  * The bars are MARGINAL standard errors. They are inflated by dataset
    difficulty, which is common to all models and cancels in a paired
    comparison, so two bars can overlap while the models are cleanly
    separated: on GC, MedianPois -0.987+/-0.012 and STAR-NN -1.004+/-0.012
    overlap, yet their paired gap is 0.017+/-0.004. OVERLAP IS NOT A TIE.
  * Nothing here encodes Table 1's bolding rule (paired interval covers zero).
    Earlier drafts ringed those models; the rings were dropped.

So the figure does not carry the claims the table carried. If the table stays
commented out, any text asserting a paired comparison has to be reworded.

-----------------------------------------------------------------------------
LAYOUT NOTES, all of which were arrived at by measurement rather than taste

SIZE. \\linewidth = \\textwidth = 462.27pt = 6.397in, obtained by compiling
preamble_JASA.tex's \\addtolength lines against \\documentclass[12pt]{article}.
The canvas is FIGW = 14.6in, so \\includegraphics[width=\\linewidth] scales it
by 0.438; every size below is reported in both figure and printed points when
the script runs. This matches make_factorfig.py's convention of drawing large
and letting LaTeX scale down -- the two Section 6.3 figures must agree, or the
same nominal font size lands at two different sizes in one section.

MODELS ON THE Y AXIS. With 4 panels x 8 models, rotated x labels clear each
other by slot*sin(theta) where slot is a panel WIDTH over 8 columns, which at
\\linewidth is far too small: even fully vertical labels only reached 7.7pt
printed, and 30 degrees reached 5.1pt. On the y axis the pitch is a panel
HEIGHT over 8 rows, nothing rotates, and the models are named once rather than
four times.

LABEL SIZE IS SOLVED, NOT SET. The script renders once, measures the realised
row pitch and line height, and redraws at the largest size leaving GAP_FRAC of
a line height of clearance. Value-axis ticks get their own smaller size: they
are upright numbers packed along the panel, so their constraint is horizontal
(n_ticks * label width < panel width) and unrelated to the row pitch.

PANEL LIMITS. Each panel keeps its own scale -- the four DGPs sit 2.5 nats
apart and NB's spread is ~4x GC's -- but the limits are solved so the best
model's mean falls at LINE_POS in every panel, which keeps the panels on
comparable round-numbered ranges. That position is no longer marked by a rule.
Consequence worth a caption note: equal horizontal distances in different
panels are NOT equal numbers of nats.
-----------------------------------------------------------------------------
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
                      # width the two caps plus the connecting line box in the
                      # dot, so short-SE models render as squares and marker
                      # SHAPE silently encodes SE size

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

# DISPLAY names, matching make_tables.py's MODELS list and the prose in
# 6_3_factormodel.tex. MedPois / MedNB were MedianPois / MedianNB here until
# 19 Dec 2026, which named the same model two ways inside one section.
MODELS = [("poisson",      "Poisson",            "parent"),
          ("nb",           "NB",                 "parent"),
          ("medpois",      "MedPois",            "orderstat"),
          ("mednb",        "MedNB",              "orderstat"),
          ("star_id",      r"STAR-G-$x$",        "starg"),
          ("star_sqrt",    r"STAR-G-$\sqrt{x}$", "starg"),
          ("starnnf_id",   r"STAR-NN-$x$",       "starnn"),
          ("starnnf_sqrt", r"STAR-NN-$\sqrt{x}$", "starnn")]

# Okabe-Ito, except STAR-NN, which is red by request. That guarantee covers the
# Okabe-Ito SET, not a substitution into it, and this is the risky one: red and
# STAR-G's vermillion #D55E00 sit close in hue and collapse toward the same
# brown under deuteranopia / protanopia, and they are the two families a reader
# most needs to separate. It is survivable only because there is no legend and
# every model is NAMED, so colour groups rather than identifies. Set
# STARG_AMBER = True to move STAR-G to Okabe-Ito's #E69F00 and restore the
# separation.
STARG_AMBER = False
COLOR = {"parent": "#999999", "orderstat": "#0072B2",
         "starg": "#E69F00" if STARG_AMBER else "#D55E00",
         "starnn": "#B2182B"}

# Matches the manuscript's notation (6_1_intro.tex, Eq. eq:inforate), where the bar
# denotes the average over held-out points. The draft writes it with \shortoverline,
# a \mkern-based tightened bar; mathtext parses neither \shortoverline nor \mkern, so
# plain \overline stands in. Keep the symbol here in step with the draft macro.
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

    # Named ONCE, on the left panel, and set AFTER the loop: under sharey the
    # panels share one y axis, so a later panel's set_yticks() resets the
    # shared labels to the numeric default and silently wipes the names.
    axes[0].set_yticks(POS)
    axes[0].set_yticklabels([l for _, l, _ in MODELS], fontsize=fs)

    lab = fig.supxlabel(XLAB, fontsize=fs_t)
    fig.tight_layout(rect=(0, 0.02, 1, 1.0))
    fig.subplots_adjust(wspace=0.10)

    # Pin the axis label a fixed gap below the lowest tick label, and centre it
    # on the BLOCK OF PANELS. supxlabel centres on the figure, which includes
    # the model-name column, and sits at a figure-relative y that drifts with
    # FIGH.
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
    # Revision 2 reruns the same 8x4 grid on the staircase design (results_stair.csv).
    # Same columns, same sign convention, so only the path changes.
    ap.add_argument("--csv", default=None,
                    help="packed per-cell CSV to read instead of results_b.csv")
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
