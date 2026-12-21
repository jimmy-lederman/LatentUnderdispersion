#!/usr/bin/env python3
"""Figure 8: Section 6.3 factor loadings, truth against six fitted models.

Usage: python3 make_factorfig.py [seed] [A|B] [--no-draft]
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
SEED = int(ARGS[0]) if ARGS else 101      # 101 is the seed the draft's figure shows
DATASET = "CMP"
HERE = os.path.dirname(os.path.abspath(__file__))
DRAFT_FIGS = os.path.join(HERE, "..", "..", "..", "..", "draft", "figures")
DRAFT_NAME = "factorsfig.pdf"

DATADIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/stair_data")
SAMPDIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/stair_samples.nosync")

PANELS = [("medpois", "MedPoisson", False),
          ("mednb", "MedNB", False),
          ("starnnf_id", "STAR-NN", False),
          ("poisson", "Poisson", False),
          ("nb", "NB", False),
          ("star_id", "STAR-G + Varimax", True)]

DIV = "RdBu_r"   # shared diverging scale for all loading tiles, white at zero
DATA_CMAP = LinearSegmentedColormap.from_list("wdata", ["white", "#C62828"])


# ---------------------------------------------------------------- load
Y, Utrue, loadings = load_panels(DATASET, SEED, DATADIR, SAMPDIR, PANELS)
N = Y.shape[0]

mpl.rcParams["mathtext.fontset"] = "cm"

FS_AXIS = 21    # i, j, k and the two colorbar quantities
FS_TITLE = 18   # model names and "True factor matrix"
FS_PANEL = 26   # the (a) / (b) markers
FS_TICK = 14    # colorbar tick numbers


def style(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(1.8)


def draw_loadings(ax, A, vlim):
    """One loading tile at TRUE magnitude on the shared scale (see COLOR above).

    Symmetric limits fix white at zero, so the non-negative fits occupy only the
    upper half of the colorbar while STAR-G spans both -- that asymmetry is the
    constraint being displayed, not an artifact of the scaling.
    """
    ax.imshow(A, cmap=DIV, vmin=-vlim, vmax=vlim,
              aspect="auto", interpolation="nearest")
    style(ax)


fig = plt.figure(figsize=(19.4, 4.9))
outer = fig.add_gridspec(1, 3, width_ratios=[0.58, 0.34, 1.0], wspace=0.08,
                         left=0.035, right=0.965, top=0.90, bottom=0.15)

axa = fig.add_subplot(outer[0, 0])
im = axa.imshow(Y, cmap=DATA_CMAP, aspect="equal", interpolation="nearest")
axa.set_xticks(np.arange(-0.5, Y.shape[1], 1), minor=True)
axa.set_yticks(np.arange(-0.5, N, 1), minor=True)
axa.grid(which="minor", color="0.75", linewidth=0.4)
axa.tick_params(which="both", bottom=False, left=False,
                labelbottom=False, labelleft=False)
style(axa)
axa.set_xlabel("$j$", fontsize=FS_AXIS, labelpad=9)
axa.set_ylabel("$i$", fontsize=FS_AXIS, labelpad=15, rotation=0, va="center")
cb_data = fig.colorbar(im, ax=axa, fraction=0.030, pad=0.06)
cb_data.ax.set_title("$Y_{i,j}$", fontsize=FS_AXIS, pad=16)
cb_data.ax.tick_params(labelsize=FS_TICK)

# One symmetric limit for every tile, including the truth, so all of them are on
# a genuinely common scale rather than each normalized to itself.
VLIM = max([np.abs(Utrue).max()] + [np.abs(loadings[k]).max() for k, _, _ in PANELS])

_clip = os.environ.get("CLIP")
if _clip:
    _ref = max([np.abs(Utrue).max()] +
               [np.abs(loadings[k]).max() for k, _, g in PANELS if not g])
    _cap = float(_clip) * _ref
    if _cap < VLIM:
        print(f"  CLIP: bar capped at {_cap:.3f} (was {VLIM:.3f}); "
              f"STAR-G max {max(np.abs(loadings[k]).max() for k, _, g in PANELS if g):.3f} saturates")
        VLIM = _cap

grid = outer[0, 2].subgridspec(2, 3, wspace=0.18, hspace=0.30)
tiles = []
for i, (key, label, _) in enumerate(PANELS):
    ax = fig.add_subplot(grid[i // 3, i % 3])
    draw_loadings(ax, loadings[key], VLIM)
    ax.set_title(label, fontsize=FS_TITLE, pad=5)
    if i % 3 == 0:
        ax.set_ylabel("$i$", fontsize=FS_AXIS, labelpad=13, rotation=0, va="center")
    if i == 4:
        ax.set_xlabel("$k$", fontsize=FS_AXIS, labelpad=6)
    tiles.append(ax)

cb_theta = fig.colorbar(ScalarMappable(norm=Normalize(-VLIM, VLIM), cmap=DIV),
                        ax=tiles, fraction=0.022, pad=0.02)
cb_theta.ax.set_title(r"$\theta_{i,k}$", fontsize=FS_AXIS, pad=11, x=1.35)
cb_theta.ax.tick_params(labelsize=FS_TICK)

tpos = tiles[0].get_position()
tw, th = tpos.width, tpos.height
DATA_GAP = 0.032
ymid = (tiles[0].get_position().y1 + tiles[3].get_position().y0) / 2
axt = fig.add_axes([cb_data.ax.get_position().x1 + DATA_GAP,
                    ymid - th / 2, tw, th])
draw_loadings(axt, Utrue, VLIM)
axt.set_title("True factor matrix", fontsize=FS_TITLE, pad=5)
# Same axes as the (b) tiles it is compared against: rows are units i, columns
# are factors k.
axt.set_ylabel("$i$", fontsize=FS_AXIS, labelpad=13, rotation=0, va="center")
axt.set_xlabel("$k$", fontsize=FS_AXIS, labelpad=6)
# Same axes as the (b) tiles it is compared against: rows are units i, columns
# are factors k.
axt.set_ylabel("$i$", fontsize=FS_AXIS, labelpad=13, rotation=0, va="center")
axt.set_xlabel("$k$", fontsize=FS_AXIS, labelpad=6)

DIV = (axt.get_position().x1 + tpos.x0) / 2
fig.add_artist(Line2D([DIV, DIV], [0.05, 0.97], color="black", linewidth=3))
fig.text(0.015, 0.035, "(a)", fontsize=FS_PANEL, va="bottom", ha="left")
fig.text(DIV + 0.012, 0.035, "(b)", fontsize=FS_PANEL, va="bottom", ha="left")

out = os.path.join(HERE, f"factorsfig_s{SEED}")
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=200)
print("wrote", out + ".pdf")

if not NO_DRAFT:
    dest = os.path.normpath(os.path.join(DRAFT_FIGS, DRAFT_NAME))
    if not os.path.isdir(os.path.dirname(dest)):
        raise SystemExit(f"draft figures dir not found: {dest}")
    shutil.copyfile(out + ".pdf", dest)
    print(f"  -> draft/figures/{DRAFT_NAME}")
