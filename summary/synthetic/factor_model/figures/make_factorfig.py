#!/usr/bin/env python3
"""Figure 8: Section 6.3 factor loadings, truth against six fitted models.

Usage: python3 make_factorfig.py [seed] [A|B] [--no-draft]
"""
import os
import shutil
import sys

import matplotlib as mpl
import numpy as np
import pandas as pd

try:
    from scipy.optimize import linear_sum_assignment
    from statsmodels.multivariate.factor_rotation import rotate_factors
except ImportError:
    sys.exit("needs scipy (Hungarian matching) and statsmodels (varimax): "
             "pip install scipy statsmodels")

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
SEED = int(ARGS[0]) if ARGS else 101      # 101 is the seed the draft's figure shows
DATASET = "CMP"
HERE = os.path.dirname(os.path.abspath(__file__))
DRAFT_FIGS = os.path.join(HERE, "..", "..", "..", "..", "draft", "figures")
DRAFT_NAME = "factorsfig.pdf"

DATADIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/stair_data")
SAMPDIR = os.path.join(HERE, "../../../../output/synthetic/factor_model/stair_samples.nosync")
DATAFILE, TRUTHFILE = f"{DATASET}_Y_{SEED}.csv", f"{DATASET}_U_NK_{SEED}.csv"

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
        A = A / A.sum(axis=0, keepdims=True)
    loadings[key] = A
    print(f"aligned {key}" + ("  (per-draw varimax, columns rescaled to sum 1)"
                              if gaussian else ""))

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
