#!/usr/bin/env python3
"""Render Figure-7b-style factor heatmaps from the CSVs written by
factor_heatmaps.jl: true factors + posterior-mean U for each model.
Non-negative panels use Reds; any panel with negative values uses a
zero-centered diverging map (like the STAR panel in the paper's Fig 7b)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "factor_heatmaps")

panels = [("true.csv", "True factors"),
          ("MedPois.csv", "MedPois"),
          ("STAR_gauss_id.csv", "STAR (Gaussian)"),
          ("STARNNF_id.csv", "STAR-NNF id"),
          ("STARNNF_sqrt.csv", "STAR-NNF sqrt")]

mats = [(np.loadtxt(os.path.join(D, f), delimiter=","), t) for f, t in panels if os.path.exists(os.path.join(D, f))]

fig, axes = plt.subplots(1, len(mats), figsize=(2.3 * len(mats), 3.6))
for ax, (U, title) in zip(np.atleast_1d(axes), mats):
    if U.min() < -1e-9:
        v = np.abs(U).max()
        im = ax.imshow(U, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    else:
        im = ax.imshow(U, cmap="Reds", vmin=0, vmax=U.max(), aspect="auto")
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(U.shape[1]))
    ax.set_xticklabels([f"k={k+1}" for k in range(U.shape[1])], fontsize=7)
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.8)
axes_flat = np.atleast_1d(axes)
axes_flat[0].set_ylabel("row i", fontsize=9)
fig.suptitle("Recovered factor loadings U (posterior mean, permutation-aligned to truth) — CMP data", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93))
out = os.path.join(D, "factor_heatmaps.png")
fig.savefig(out, dpi=150)
print("wrote", os.path.relpath(out, HERE))
