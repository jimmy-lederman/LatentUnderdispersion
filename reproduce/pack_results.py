#!/usr/bin/env python3
"""Pack a sweep's per-cell CSVs into one file, so the repository ships 3 files per design
instead of 24,000.

Each Section 6.3 sweep writes one single-row CSV per (dataset, model, seed) cell -- 8000 of
them -- because that is what makes a SLURM array restartable. Those are the right thing on
the cluster and the wrong thing in a clone: 4 KB of filesystem block per 200 bytes of data,
and a checkout that takes minutes. This concatenates each directory into <dir>.csv next to
it; cluster/make_tables.py reads the packed file whenever the exploded directory is absent,
so a reviewer runs exactly the same generator the author does.

Rows are sorted by (dataset, model, seed) so the packed file is stable across runs and a
re-pack produces no diff when nothing changed.

usage:  python3 reproduce/pack_results.py [dir ...]
        with no arguments, packs the three design-B sweeps behind Table 1 and Table D.1,
        and the two sparse-prior grids behind Table D.3.
"""
import glob
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTH   = os.path.join(ROOT, "analysis", "synthetic")
CLUSTER = os.path.join(SYNTH, "factor_model", "cluster")
SPARSE  = os.path.join(SYNTH, "sparse_priors")
DEFAULT = ([os.path.join(CLUSTER, d) for d in ("results_b", "results_b_diag", "results_b_cos")]
           + [os.path.join(SPARSE, d) for d in ("results_b", "results_b_a1_closedform")])

SORT_KEYS = ["dataset", "model", "ac", "seed"]


def pack(d):
    files = sorted(glob.glob(os.path.join(d, "*.csv")))
    if not files:
        print(f"  {os.path.basename(d)}: no per-cell CSVs, skipping")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = [k for k in SORT_KEYS if k in df.columns]
    if keys:
        df = df.sort_values(keys).reset_index(drop=True)
    out = d.rstrip("/") + ".csv"
    df.to_csv(out, index=False)
    print(f"  {os.path.basename(d)}: {len(files)} cells -> {os.path.basename(out)} "
          f"({os.path.getsize(out) / 1e6:.1f} MB)")


def main():
    dirs = sys.argv[1:] or DEFAULT
    print("packing:")
    for d in dirs:
        if not os.path.isdir(d):
            print(f"  {d}: not a directory, skipping")
            continue
        pack(d)


if __name__ == "__main__":
    main()
