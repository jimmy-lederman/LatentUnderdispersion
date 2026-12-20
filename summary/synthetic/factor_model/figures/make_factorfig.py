#!/usr/bin/env python3
"""Build the Section 6.3 factor figure end to end, replacing the hand-assembled
Keynote version.

  panel (a)  the observed count matrix and, beside it, the TRUE factor loadings
  panel (b)  posterior mean loadings for each of the six fitted models, two rows
             of three, including the STAR-NN variant added in revision 2

Everything derives from run output, so the figure cannot drift from the tables:
  data   output/synthetic/factor_model/gen_data/CMP_Y_<seed>.csv        (design B)
  truth  output/synthetic/factor_model/gen_data/CMP_U_NK_<seed>.csv     (design B)
  fits   output/synthetic/factor_model/figsamples_b/CMP_<model>_<seed>_samples.jld

Usage: python3 make_factorfig.py [seed] [A|B] [--no-draft]
       (default: seed 1, design B; writes beside this script AND into
       draft/figures/factorsfig.pdf, which is what the paper includes)

The .jld files are written by JLD.jl, which is HDF5 underneath, so h5py reads
them directly -- no Julia round trip. Note HDF5 exposes the axes REVERSED
relative to Julia's column-major layout: U is (K, N, draws) here where Julia
sees (draws, N, K).

ALIGNMENT. Factor columns are identified only up to permutation and, under
Gaussian priors, up to a full orthogonal rotation. Each model's loadings are
therefore matched to the truth before plotting: permute within each chain onto
that chain's first draw, permute chains onto chain 1, average, then permute onto
the truth, finally matching signs per column. Every one of those permutations is
the Hungarian match on the correlations between the two sets of columns (see
best_perm). Skipping this would make the panels incomparable -- the figure would
be meaningless rather than merely unflattering to STAR.

ROTATION (STAR-G only). The non-negative fits need nothing beyond the above: a
permutation is the whole of their non-identifiability. STARMFG instead puts iid
Gaussian priors on BOTH factors, so theta -> theta R, phi -> R' phi leaves mu and
the prior density exactly unchanged for any orthogonal R, and the posterior is
exactly invariant over that orbit. The chains duly wander across it -- the median
geodesic rotation from a chain's own first draw is ~120 degrees, against ~126 for
a Haar-random rotation -- so a raw posterior mean of theta is an average over
rotations and retains only 13% of a single draw's Frobenius norm (STAR-NN keeps
80%). Plotting that shows the symmetry, not the fit.

So each STAR-G draw is first rotated to its own varimax representative and the
permutation and sign that varimax leaves free are canonicalized onto a within-
chain reference, BEFORE averaging. This is a relabeling, not a refit: phi is
counter-rotated so mu is untouched. It is also not smuggling in the answer --
the rotation never looks at the truth, and the four chains, aligned only to one
another, then land on the same loading matrix to within a couple of percent of
the largest entry, against a complete disagreement without it.

COLOR. Every tile is drawn at its TRUE magnitude on one shared diverging
blue-white-red scale with white at zero, so the colorbar reads in the units of
theta and tiles are directly comparable to each other and to the truth.

This is possible because theta_k ~ Dirichlet(1) constrains each factor column to
the simplex: the columns of every non-negative fit, and of the truth, sum to
exactly 1. The scale ambiguity that generally afflicts a factorization -- theta
-> theta*c with phi -> phi/c leaving theta*phi unchanged -- is removed by that
prior, so the magnitudes are identified and rescaling each tile to its own
maximum would discard real information.

STAR-G has no such constraint, and after the rotation above its column sums are
~(12.2, 11.0, 11.2): the theta/phi scale split is itself unidentified under
Gaussian priors (theta -> theta*c, phi -> phi/c), so nothing pins its magnitude.
Left alone it would set the shared VLIM to 2.17 against the truth's 0.171 and
wash out every other tile. Its columns are therefore rescaled to sum to 1, which
is exactly the convention the Dirichlet prior imposes on the others -- a choice
of representative within the orbit, not a change to the fit. All three column
sums are far from zero, so the rescaling is numerically harmless.

STAR-G remains the only tile reaching the blue half, since the others cannot be
negative. About 10% of its mass stays negative even after rotation -- that
residue is the constraint made visible.
"""
import os
import shutil
import sys

import matplotlib as mpl
import numpy as np
import pandas as pd

# Both alignment steps are off-the-shelf: scipy solves the label-matching
# assignment problem, statsmodels does the varimax optimization. Neither is
# reimplemented here (see best_perm and varimax below).
try:
    from scipy.optimize import linear_sum_assignment
    from statsmodels.multivariate.factor_rotation import rotate_factors
except ImportError:
    sys.exit("needs scipy (Hungarian matching) and statsmodels (varimax): "
             "pip install scipy statsmodels")

# JLD.jl wrote these with compress=true, which is Blosc (HDF5 filter 32001).
# h5py does not bundle that filter, so importing hdf5plugin -- which registers
# it -- must happen BEFORE the first read, or the read fails with a missing
# plugin-directory error rather than anything informative.
try:
    import hdf5plugin  # noqa: F401  (registers the Blosc filter as a side effect)
except ImportError:
    sys.exit("needs hdf5plugin to read the Blosc-compressed .jld files: "
             "pip install hdf5plugin")
import h5py

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

NO_DRAFT = "--no-draft" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--no-draft"]
SEED = int(ARGS[0]) if ARGS else 1
DESIGN = ARGS[1].upper() if len(ARGS) > 1 else "B"
assert DESIGN in ("A", "B", "C"), "design must be A, B or C"
DATASET = "CMP"
HERE = os.path.dirname(os.path.abspath(__file__))
DRAFT_FIGS = os.path.join(HERE, "..", "..", "..", "..", "draft", "figures")
DRAFT_NAME = "factorsfig.pdf"

# DESIGN A is the submitted experiment: one fixed matrix per DGP. Its CMP matrix
# carries the factordata.Rmd orientation bug -- the CMP chunk omits the
# `Y <- t(Y)` the other three chunks apply, so its ROWS index Phi while
# CMPU_NK2.csv is Theta. Plotting loadings against that truth compares the wrong
# axes; it is why design A's CMP cosine sat at 0.93-0.94 against 0.99 elsewhere.
# DESIGN B redraws a dataset per seed with the transpose applied uniformly, so
# truth and data agree by construction. The paper's tables are all design B, so
# the figure defaults to B; pass "A" only to reproduce the submitted version.
if DESIGN == "A":
    # Design A data does not ship; this branch needs an archive that still has it.
    DATADIR = os.path.join(HERE, "../../../../revison_experiments/factorexperiment/data")
    SAMPDIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/figsamples")
    DATAFILE, TRUTHFILE = f"{DATASET}factor.csv", f"{DATASET}U_NK2.csv"
elif DESIGN == "C":
    # REVISION 2 staircase design: Theta's three supports overlap
    # (1:11, 6:18, 14:20+1:6) and all four DGPs share one Theta base shape.
    # Same per-seed structure as B, different data directory; samples come back
    # from the cluster into a .nosync dir so iCloud leaves 16 GB of JLD alone.
    DATADIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/stair_data")
    SAMPDIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/stair_samples.nosync")
    DATAFILE, TRUTHFILE = f"{DATASET}_Y_{SEED}.csv", f"{DATASET}_U_NK_{SEED}.csv"
else:
    DATADIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/gen_data")
    SAMPDIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/figsamples_b")
    DATAFILE, TRUTHFILE = f"{DATASET}_Y_{SEED}.csv", f"{DATASET}_U_NK_{SEED}.csv"

# Panel (b), filled row-major into 2x3. Each COLUMN pairs a model with its
# counterpart, so every vertical neighbour differs in exactly one thing:
#   MedPoisson / Poisson    order statistic layer vs its base distribution
#   MedNB      / NB         likewise
#   STAR-NN    / STAR-G     same STAR likelihood, non-negative vs Gaussian prior
# (model key, label, Gaussian prior?)
PANELS = [("medpois", "MedPoisson", False),
          ("mednb", "MedNB", False),
          ("starnnf_id", "STAR-NN", False),
          ("poisson", "Poisson", False),
          ("nb", "NB", False),
          ("star_id", "STAR-G + Varimax", True)]

DIV = "RdBu_r"   # shared diverging scale for all loading tiles, white at zero
DATA_CMAP = LinearSegmentedColormap.from_list("wdata", ["white", "#C62828"])


def readmat(fname):
    return pd.read_csv(os.path.join(DATADIR, fname)).iloc[:, 1:].to_numpy(float)


def _normcols(A):
    """Column-centered, unit-norm copy, for correlations as a matrix product."""
    B = A - A.mean(axis=0, keepdims=True)
    n = np.linalg.norm(B, axis=0, keepdims=True)
    return B / np.where(n == 0, 1.0, n)


def best_perm(ref, cand):
    """The permutation p of cand's columns maximizing sum_k |cor(ref_k, cand_p[k])|.

    This is a linear assignment problem on the 3x3 correlation matrix, solved
    exactly by scipy's Hungarian (Jonker-Volgenant) routine. Enumerating all
    3! = 6 permutations gives the identical answer on every draw here; the
    solver is used so the step has a name a reader can look up.
    """
    S = np.abs(_normcols(ref).T @ _normcols(cand))
    return linear_sum_assignment(S, maximize=True)[1]


def varimax(A):
    """Kaiser's (1958) varimax rotation R for the loading matrix A: the
    orthogonal R maximizing the variance of the squared loadings within each
    column of A R -- i.e. the rotation that comes closest to giving each factor
    a few large loadings and many near-zero ones.

    statsmodels does the optimization (gradient projection). What it does not do
    is Kaiser normalization, so we divide each row by its communality first, as
    R's stats::varimax and every other standard implementation do by default.
    That is not cosmetic here: without it the rotation these draws land on is a
    different one, by up to 9 in units where a loading is ~1.

    R is returned rather than the rotated matrix, because the caller applies it
    to the UNnormalized A -- which is what undoes the normalization.
    """
    h = np.linalg.norm(A, axis=1, keepdims=True)
    return rotate_factors(A / np.where(h == 0, 1.0, h), "varimax")[1]


def aligned_mean(path, Utrue, rotate=False):
    """Posterior mean loadings, aligned. rotate=True adds the per-draw varimax
    step STAR-G needs (see ROTATION above); the non-negative fits pass False."""
    with h5py.File(path, "r") as f:
        U = f["U"][:]                       # (K, N, draws)
        nch = int(f["nchains"][()])
        ns = int(f["nsamples"][()])
    K, N, G = U.shape
    U = np.transpose(U, (2, 1, 0)).astype(float)      # -> (draws, N, K)

    if rotate:
        # phi is counter-rotated by R' in the same step, so mu = theta phi is
        # unchanged; phi is not plotted, so only theta is carried forward here.
        for g in range(G):
            U[g] = U[g] @ varimax(U[g])

    Ua = np.empty_like(U)
    for ch in range(nch):
        lo = ch * ns
        ref = U[lo]
        for s in range(ns):
            g = lo + s
            Ua[g] = U[g][:, best_perm(ref, U[g])]
            if rotate:
                for k in range(K):
                    if np.dot(ref[:, k], Ua[g][:, k]) < 0:
                        Ua[g][:, k] *= -1
    ref1 = Ua[0]
    for ch in range(1, nch):
        lo, hi = ch * ns, (ch + 1) * ns
        p = best_perm(ref1, Ua[lo:hi].mean(axis=0))
        Ua[lo:hi] = Ua[lo:hi][:, :, p]
        if rotate:
            m = Ua[lo:hi].mean(axis=0)
            for k in range(K):
                if np.dot(ref1[:, k], m[:, k]) < 0:
                    Ua[lo:hi, :, k] *= -1

    Um = Ua.mean(axis=0)
    Um = Um[:, best_perm(Utrue, Um)]
    for k in range(K):                                # sign match (Gaussian only in practice)
        if np.dot(Utrue[:, k], Um[:, k]) < 0:
            Um[:, k] *= -1
    return Um


# ---------------------------------------------------------------- load
Y = readmat(DATAFILE)
raw = readmat(TRUTHFILE)
N = Y.shape[0]
Utrue = raw if raw.shape[0] == N else raw.T

loadings = {"truth": Utrue}
for key, _, gaussian in PANELS:
    path = os.path.join(SAMPDIR, f"{DATASET}_{key}_{SEED}_samples.jld")
    if not os.path.exists(path):
        sys.exit(f"missing {path} -- rsync the sample file for seed {SEED}")
    A = aligned_mean(path, Utrue, rotate=gaussian)
    if gaussian:
        # Put it on the others' simplex convention so the shared colorbar means
        # the same thing on every tile; see COLOR above for why this is a choice
        # of representative rather than a rescaling of the fit.
        A = A / A.sum(axis=0, keepdims=True)
    loadings[key] = A
    print(f"aligned {key}" + ("  (per-draw varimax, columns rescaled to sum 1)"
                              if gaussian else ""))

# ---------------------------------------------------------------- draw
# Math renders in Computer Modern to match the LaTeX document; matplotlib's
# default mathtext is DejaVu italic, which reads as a different typeface beside
# the sans-serif panel titles.
mpl.rcParams["mathtext.fontset"] = "cm"

# Type sizes. The canvas is 19.4in wide but renders at ~6.5in in the paper, a
# 3x reduction, so these are set large in figure units to stay legible on the
# page. Kept as named constants because they must move together -- bumping one
# in isolation is what makes a figure look unbalanced.
FS_AXIS = 21    # i, j, k and the two colorbar quantities
FS_TITLE = 18   # model names and "True factor matrix"
FS_PANEL = 26   # the (a) / (b) markers
FS_TICK = 14    # colorbar tick numbers


def style(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        # Heavier than matplotlib's default: at 0.6pt the border read lighter
        # than the 0.75-grey interior gridlines, so the matrices looked
        # unbounded. Colour is left at the default.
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


# 19.4 wide, not 15.5. At \linewidth the rendered HEIGHT is what the page sees,
# and the figure this replaced was 19.44 x 4.17in (aspect 4.67), so it occupied
# ~1.39in. At 15.5 x 4.9 (aspect 3.16) the same width renders ~2.05in tall, half
# again as much page. Widening rather than shortening keeps every element at the
# absolute size tuned here -- tile proportions, font sizes, label pads -- and
# spends the extra room horizontally, where the 2x3 block has slack.
fig = plt.figure(figsize=(19.4, 4.9))
# Panel (a) holds the data and the true loadings; panel (b) the six fits. The
# left ratio keeps the square 20x20 heatmap close to filling its box -- a wider
# box only pads it with whitespace instead of enlarging it. The bottom margin
# leaves a clear strip for the (a)/(b) labels so they never sit over a tile.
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
# Colorbar labels go ABOVE the bar rather than beside it. matplotlib's default
# runs them sideways up a vertical bar; set_label(rotation=0) turns them upright
# but pushes them right, where they collide with the next panel or fall off the
# canvas. A title sits upright and takes no horizontal room.
cb_data.ax.set_title("$Y_{i,j}$", fontsize=FS_AXIS, pad=16)
cb_data.ax.tick_params(labelsize=FS_TICK)

# One symmetric limit for every tile, including the truth, so all of them are on
# a genuinely common scale rather than each normalized to itself.
VLIM = max([np.abs(Utrue).max()] + [np.abs(loadings[k]).max() for k, _, _ in PANELS])

# STAR-G's column-sum rescaling fixes the SCALE but not the SHAPE: on some seeds
# its mass piles onto a few rows, so after rescaling it still reaches several
# times the truth's maximum and, through the shared bar, flattens every other
# tile to near-white. Measured on design C: seed 22 leaves the other six tiles
# 82% of the bar, seed 145 leaves them 23%.
#
# CLIP caps the bar at CLIP x the largest value among the truth and the five
# NON-STAR-G tiles, whose magnitudes are pinned by their Dirichlet priors. Tiles
# beyond it saturate rather than rescale, so no tile is silently renormalised and
# only STAR-G's extreme rows are clipped. Unset => previous behaviour exactly.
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
    # Axes are labelled only on the outer edge, as in panel (a): rows are units
    # i, columns are factors k, and repeating that on all six tiles would be
    # noise. i on the left column, k under the MIDDLE tile of the bottom row so
    # it reads as labelling the whole three-column block rather than one tile.
    if i % 3 == 0:
        ax.set_ylabel("$i$", fontsize=FS_AXIS, labelpad=13, rotation=0, va="center")
    if i == 4:
        ax.set_xlabel("$k$", fontsize=FS_AXIS, labelpad=6)
    tiles.append(ax)

# One shared colorbar for panel (b), in the units of theta. Drawn before the
# truth tile is placed, because stealing space from the tiles changes their
# boxes and the truth tile is sized from one of them.
cb_theta = fig.colorbar(ScalarMappable(norm=Normalize(-VLIM, VLIM), cmap=DIV),
                        ax=tiles, fraction=0.022, pad=0.02)
cb_theta.ax.set_title(r"$\theta_{i,k}$", fontsize=FS_AXIS, pad=11, x=1.35)
cb_theta.ax.tick_params(labelsize=FS_TICK)

# The truth tile takes its width and height from an ALREADY-PLACED (b) tile, so
# it matches them exactly whatever the grid geometry, and is vertically centered
# on the tile block. Its left edge is set from the data colorbar rather than
# from a gridspec cell, which is what actually controls the gap the eye sees --
# matplotlib does not count colorbar tick labels in the gridspec box.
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

# Panel labels and the divider sit in FIGURE coordinates, so the figure is saved
# without bbox_inches="tight" -- tight cropping rescales those coordinates after
# the fact and silently moves both. The divider is placed midway between the
# truth tile and the grid, so it tracks any layout change without crowding
# either side.
DIV = (axt.get_position().x1 + tpos.x0) / 2
fig.add_artist(Line2D([DIV, DIV], [0.05, 0.97], color="black", linewidth=3))
fig.text(0.015, 0.035, "(a)", fontsize=FS_PANEL, va="bottom", ha="left")
fig.text(DIV + 0.012, 0.035, "(b)", fontsize=FS_PANEL, va="bottom", ha="left")

out = os.path.join(HERE, {"B": "factorsfig", "A": "factorsfig_A",
                           "C": f"factorsfig_C_s{SEED}"}[DESIGN])
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=200)
print("wrote", out + ".pdf")

# The draft includes draft/figures/factorsfig.pdf, which is a SEPARATE file from
# the one written above -- \includegraphics in 6_3_factormodel.tex resolves
# against draft/, not against this directory. Keeping the two in step by hand is
# how the draft's copy came to be a month older than this script. Install it
# here instead, exactly as make_inforate_fig.py does for the other Section 6.3
# figure. Design A only reproduces the submitted figure for comparison and is
# never what the draft shows, so it is not copied.
if DESIGN == "B" and not NO_DRAFT:
    dest = os.path.normpath(os.path.join(DRAFT_FIGS, DRAFT_NAME))
    if not os.path.isdir(os.path.dirname(dest)):
        raise SystemExit(f"draft figures dir not found: {dest}")
    shutil.copyfile(out + ".pdf", dest)
    print(f"  -> draft/figures/{DRAFT_NAME}")
