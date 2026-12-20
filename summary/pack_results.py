#!/usr/bin/env python3
"""Pack a sweep's per-cell CSVs into the single file the repository ships.

Usage: python3 summary/pack_results.py [dir ...]
With no arguments, packs the Section 6.3 sweep and the Appendix D.3 sparse grid.
Run this after re-running a grid: the packed copy is what ships.
"""
import glob
import os
import sys

import pandas as pd

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT    = os.path.join(ROOT, "output", "synthetic", "factor_model")
SUMM   = os.path.join(ROOT, "summary", "synthetic")

DEFAULT = [
    (os.path.join(OUT, "results_stair"),
     os.path.join(SUMM, "factor_model", "results_stair.csv")),
    (os.path.join(OUT, "sparse_priors", "results_b"),
     os.path.join(SUMM, "sparse_priors", "results_b.csv")),
]

SORT_KEYS = ["dataset", "model", "ac", "seed"]


def resolve(d):
    """Sweep output is sometimes carried in a .nosync directory so macOS does not
    upload it to iCloud. Accept either name, and take the fuller one."""
    cands = [(len(glob.glob(os.path.join(c, "*.csv"))), c) for c in (d, d + ".nosync")]
    n, c = max(cands)
    return c if n else None


def pack(d, dest):
    src = resolve(d)
    if src is None:
        print(f"  {os.path.basename(d)}: no per-cell CSVs, skipping")
        return
    files = sorted(glob.glob(os.path.join(src, "*.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = [k for k in SORT_KEYS if k in df.columns]
    if keys:
        df = df.sort_values(keys).reset_index(drop=True)
    before = open(dest, "rb").read() if os.path.isfile(dest) else None
    df.to_csv(dest, index=False)
    after = open(dest, "rb").read()
    state = "unchanged" if before == after else ("UPDATED" if before else "new")
    print(f"  {os.path.basename(src)}: {len(files)} cells -> "
          f"{os.path.relpath(dest, ROOT)} ({len(after) / 1e6:.1f} MB, {state})")


def main():
    args = sys.argv[1:]
    pairs = [(a, a.rstrip("/") + ".csv") for a in args] if args else DEFAULT
    print("packing:")
    for d, dest in pairs:
        pack(d, dest)


if __name__ == "__main__":
    main()
