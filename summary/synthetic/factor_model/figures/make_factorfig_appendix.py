#!/usr/bin/env python3
"""Appendix companion to Figure 8: the same recovery panel for the three DGPs
the main text does not show -- gamma count, Poisson and negative binomial.

One row per DGP, each row laid out exactly as Figure 8: the observed counts and
the true loadings on the left, the six fitted models on the right. The fits and
the alignment come from factorfig_lib, the same code Figure 8 uses, so the rows
are comparable to it and to each other.

Each row carries its OWN colorbars. The count scales differ by an order of
magnitude across these DGPs (mean Y is 1.2 / 6.3 / 17.6), and a shared count
bar would flatten the gamma-count row; theta is on the simplex in every
non-negative fit, so its bars are nearly common already but are kept per-row
for the same reason the CLIP cap exists -- one row's STAR-G must not set the
scale for another's.

Usage: python3 make_factorfig_appendix.py [seed] [--no-draft]
       CLIP=<x> caps each row's theta bar at x times that row's largest
       non-STAR-G loading, as in make_factorfig.py.
"""
import os
import shutil
import sys

import matplotlib as mpl
import numpy as np

from factorfig_lib import load_panels

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

NO_DRAFT = "--no-draft" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--no-draft"]
SEED = int(ARGS[0]) if ARGS else 101      # the seed Figure 8 shows, on its own DGP
HERE = os.path.dirname(os.path.abspath(__file__))
DRAFT_FIGS = os.path.join(HERE, "..", "..", "..", "..", "draft", "figures")
DRAFT_NAME = "factorsfig_appendix.pdf"

DATADIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/stair_data")
SAMPDIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/stair_samples.nosync")

# The three DGPs of Section 6.3 that Figure 8 leaves out; CMP is the main text's.
ROWS = [("GC", "Gamma count"),
        ("Poisson", "Poisson"),
        ("NB", "Negative binomial")]

PANELS = [("medpois", "MedPoisson", False),
          ("mednb", "MedNB", False),
          ("starnnf_id", "STAR-NN", False),
          ("poisson", "Poisson", False),
          ("nb", "NB", False),
          ("star_id", "STAR-G + Varimax", True)]

CMAP_DIV = "RdBu_r"   # shared diverging scale for the loading tiles, white at zero
DATA_CMAP = LinearSegmentedColormap.from_list("wdata", ["white", "#C62828"])

mpl.rcParams["mathtext.fontset"] = "cm"

FS_AXIS = 21    # i, j, k and the colorbar quantities
FS_TITLE = 18   # model names and "True factor matrix"
FS_PANEL = 26   # the row markers
FS_TICK = 14    # colorbar tick numbers


def style(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(1.8)


def draw_loadings(ax, A, vlim):
    ax.imshow(A, cmap=CMAP_DIV, vmin=-vlim, vmax=vlim,
              aspect="auto", interpolation="nearest")
    style(ax)


def row_vlim(Utrue, loadings):
    """One symmetric limit for every tile in the row, with the same CLIP cap
    make_factorfig.py applies: the bar is pinned by the truth and the
    Dirichlet-constrained fits, and STAR-G saturates rather than rescaling it."""
    vlim = max([np.abs(Utrue).max()] + [np.abs(loadings[k]).max() for k, _, _ in PANELS])
    clip = os.environ.get("CLIP")
    if clip:
        ref = max([np.abs(Utrue).max()] +
                  [np.abs(loadings[k]).max() for k, _, g in PANELS if not g])
        cap = float(clip) * ref
        if cap < vlim:
            starg = max(np.abs(loadings[k]).max() for k, _, g in PANELS if g)
            print(f"  CLIP: bar capped at {cap:.3f} (was {vlim:.3f}); "
                  f"STAR-G max {starg:.3f} saturates")
            vlim = cap
    return vlim


def draw_row(sub, marker, name, Y, Utrue, loadings):
    """One Figure-8 row inside a subfigure: counts + truth | six fits."""
    N = Y.shape[0]
    # Same proportions as Figure 8, with a wider left margin for the row label.
    outer = sub.add_gridspec(1, 3, width_ratios=[0.58, 0.34, 1.0], wspace=0.08,
                             left=0.065, right=0.965, top=0.88, bottom=0.14)

    axa = sub.add_subplot(outer[0, 0])
    im = axa.imshow(Y, cmap=DATA_CMAP, aspect="equal", interpolation="nearest")
    axa.set_xticks(np.arange(-0.5, Y.shape[1], 1), minor=True)
    axa.set_yticks(np.arange(-0.5, N, 1), minor=True)
    axa.grid(which="minor", color="0.75", linewidth=0.4)
    axa.tick_params(which="both", bottom=False, left=False,
                    labelbottom=False, labelleft=False)
    style(axa)
    axa.set_xlabel("$j$", fontsize=FS_AXIS, labelpad=9)
    axa.set_ylabel("$i$", fontsize=FS_AXIS, labelpad=15, rotation=0, va="center")
    cb_data = sub.colorbar(im, ax=axa, fraction=0.030, pad=0.06)
    cb_data.ax.set_title("$Y_{i,j}$", fontsize=FS_AXIS, pad=16)
    cb_data.ax.tick_params(labelsize=FS_TICK)

    vlim = row_vlim(Utrue, loadings)

    grid = outer[0, 2].subgridspec(2, 3, wspace=0.18, hspace=0.30)
    tiles = []
    for i, (key, label, _) in enumerate(PANELS):
        ax = sub.add_subplot(grid[i // 3, i % 3])
        draw_loadings(ax, loadings[key], vlim)
        ax.set_title(label, fontsize=FS_TITLE, pad=5)
        if i % 3 == 0:
            ax.set_ylabel("$i$", fontsize=FS_AXIS, labelpad=13, rotation=0, va="center")
        if i == 4:
            ax.set_xlabel("$k$", fontsize=FS_AXIS, labelpad=6)
        tiles.append(ax)

    cb_theta = sub.colorbar(ScalarMappable(norm=Normalize(-vlim, vlim), cmap=CMAP_DIV),
                            ax=tiles, fraction=0.022, pad=0.02)
    cb_theta.ax.set_title(r"$\theta_{i,k}$", fontsize=FS_AXIS, pad=11, x=1.35)
    cb_theta.ax.tick_params(labelsize=FS_TICK)

    # The truth tile matches an already-placed fit tile exactly and is centered
    # on the block; its left edge comes from the data colorbar, which is what
    # actually sets the gap the eye sees.
    tpos = tiles[0].get_position()
    ymid = (tiles[0].get_position().y1 + tiles[3].get_position().y0) / 2
    axt = sub.add_axes([cb_data.ax.get_position().x1 + 0.032,
                        ymid - tpos.height / 2, tpos.width, tpos.height])
    draw_loadings(axt, Utrue, vlim)
    axt.set_title("True factor matrix", fontsize=FS_TITLE, pad=5)
    axt.set_ylabel("$i$", fontsize=FS_AXIS, labelpad=13, rotation=0, va="center")
    axt.set_xlabel("$k$", fontsize=FS_AXIS, labelpad=6)

    xdiv = (axt.get_position().x1 + tpos.x0) / 2
    sub.add_artist(Line2D([xdiv, xdiv], [0.05, 0.97], color="black", linewidth=3))
    # Row marker and DGP name in the left margin, reading up the row, so the
    # three rows are addressable from the caption without a title band eating
    # vertical space between them.
    sub.text(0.016, 0.52, f"({marker}) {name}", fontsize=FS_PANEL,
             rotation=90, va="center", ha="center")


ROWH = 4.9                                  # Figure 8's height, per row
fig = plt.figure(figsize=(19.4, ROWH * len(ROWS)))
subs = fig.subfigures(len(ROWS), 1, hspace=0.0)

for sub, marker, (dataset, name) in zip(subs, "abc", ROWS):
    print(f"--- {dataset}")
    Y, Utrue, loadings = load_panels(dataset, SEED, DATADIR, SAMPDIR, PANELS)
    draw_row(sub, marker, name, Y, Utrue, loadings)

out = os.path.join(HERE, f"factorsfig_appendix_s{SEED}")
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=150)
print("wrote", out + ".pdf")

if not NO_DRAFT:
    dest = os.path.normpath(os.path.join(DRAFT_FIGS, DRAFT_NAME))
    if not os.path.isdir(os.path.dirname(dest)):
        raise SystemExit(f"draft figures dir not found: {dest}")
    shutil.copyfile(out + ".pdf", dest)
    print(f"  -> draft/figures/{DRAFT_NAME}")
