#!/usr/bin/env python3
"""Render two-sample QQ plots (forward vs backward) for every scalar
parameter from the Geweke/Schein joint-distribution tests.

Reads the CSVs written by export_qq_samples.jl from qq_plots/data/ and writes
one figure per (test, g-variant, parameter block) to qq_plots/:
    <test>_<variant>_U.png, ..._V.png, ..._sigma2.png

If the sampler is correct, forward (prior) and backward (test simulator)
samples share a distribution and all QQ curves lie on the diagonal.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "qq_plots", "data")
OUT = os.path.join(HERE, "qq_plots")


def qq_panel(ax, xf, xb, title):
    q = np.linspace(0.005, 0.995, 199)
    qf = np.quantile(xf, q)
    qb = np.quantile(xb, q)
    lo = min(qf.min(), qb.min())
    hi = max(qf.max(), qb.max())
    ax.plot([lo, hi], [lo, hi], color="0.6", lw=1, zorder=1)
    ax.plot(qf, qb, ".", ms=3, zorder=2)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)


def block_figure(fwd, bwd, cols, ncols, title, path):
    n = len(cols)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.4 * nrows),
                             squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, c in zip(axes.flat, cols):
        qq_panel(ax, fwd[c].to_numpy(), bwd[c].to_numpy(), c)
    fig.suptitle(f"{title}  (x: forward quantiles, y: backward quantiles)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", os.path.relpath(path, HERE))


for d in sorted(glob.glob(os.path.join(DATA, "*"))):
    name = os.path.basename(d)  # e.g. geweke_identity
    fwd = pd.read_csv(os.path.join(d, "forward.csv"))
    bwd = pd.read_csv(os.path.join(d, "backward.csv"))

    ucols = [c for c in fwd.columns if c.startswith("U_")]
    vcols = [c for c in fwd.columns if c.startswith("V_")]

    block_figure(fwd, bwd, ucols, 6, f"{name}: U entries",
                 os.path.join(OUT, f"{name}_U.png"))
    block_figure(fwd, bwd, vcols, 5, f"{name}: V entries",
                 os.path.join(OUT, f"{name}_V.png"))

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))
    qq_panel(axes[0], fwd["sigma2"], bwd["sigma2"], "sigma2")
    qq_panel(axes[1], np.log(fwd["sigma2"]), np.log(bwd["sigma2"]),
             "log(sigma2)")
    fig.suptitle(f"{name}: sigma2  (x: forward, y: backward)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, f"{name}_sigma2.png"), dpi=150)
    plt.close(fig)
    print("wrote", os.path.relpath(os.path.join(OUT, f"{name}_sigma2.png"), HERE))
