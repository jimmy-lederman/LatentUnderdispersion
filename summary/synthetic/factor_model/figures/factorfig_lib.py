#!/usr/bin/env python3
"""Shared loading of the Section 6.3 factor-model posteriors.

Used by make_factorfig.py (Figure 8, the CMP panel in the main text) and by
make_factorfig_appendix.py (the same panel for the other three DGPs). The
alignment lives here so the two figures cannot drift apart.

The .jld files are written by JLD.jl, which is HDF5 underneath, so h5py reads
them directly. HDF5 exposes the axes REVERSED relative to Julia's column-major
layout: U is (K, N, draws) here where Julia sees (draws, N, K).
"""
import os
import sys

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


def readmat(datadir, fname):
    return pd.read_csv(os.path.join(datadir, fname)).iloc[:, 1:].to_numpy(float)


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
    step STAR-G needs; the non-negative fits pass False."""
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


def load_panels(dataset, seed, datadir, sampdir, panels, quiet=False):
    """(Y, Utrue, loadings) for one DGP at one seed.

    loadings[key] is the aligned posterior mean for each (key, label, gaussian)
    in panels. A Gaussian-prior fit has its columns rescaled to sum to 1, the
    convention the Dirichlet prior already imposes on the others, so a shared
    colorbar means the same thing on every tile -- a choice of representative
    within the rotation orbit, not a rescaling of the fit.
    """
    Y = readmat(datadir, f"{dataset}_Y_{seed}.csv")
    raw = readmat(datadir, f"{dataset}_U_NK_{seed}.csv")
    Utrue = raw if raw.shape[0] == Y.shape[0] else raw.T

    loadings = {"truth": Utrue}
    for key, _, gaussian in panels:
        path = os.path.join(sampdir, f"{dataset}_{key}_{seed}_samples.jld")
        if not os.path.exists(path):
            sys.exit(f"missing {path} -- rsync the sample file for seed {seed}")
        A = aligned_mean(path, Utrue, rotate=gaussian)
        if gaussian:
            A = A / A.sum(axis=0, keepdims=True)
        loadings[key] = A
        if not quiet:
            print(f"aligned {dataset} {key}"
                  + ("  (per-draw varimax, columns rescaled to sum 1)" if gaussian else ""))
    return Y, Utrue, loadings
