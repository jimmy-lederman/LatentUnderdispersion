#!/usr/bin/env python3
"""Pack a sweep's per-cell CSVs into one file, so the repository ships one file
instead of 24,000.

The Section 6.3 sweep writes one single-row CSV per (dataset, model, seed) cell -- 8000 of
them -- because that is what makes a SLURM array restartable. Those are the right thing on
the cluster and the wrong thing in a clone: 4 KB of filesystem block per 200 bytes of data,
and a checkout that takes minutes. This concatenates each directory into the packed file
the repository ships, which make_tables.py and make_sparse_table.py read whenever the
exploded directory is absent, so a reviewer runs exactly the same generator the author does.

Rows are sorted by (dataset, model, seed) so the packed file is stable across runs and a
re-pack produces no diff when nothing changed. RUN THIS AFTER RE-RUNNING A GRID: the packed
copy is what ships, and nothing else updates it. Appendix D.3's timing columns were wrong
in the reviewer tree for six weeks because a re-run grid was never re-packed.

usage:  python3 summary/pack_results.py [dir ...]
        with no arguments, packs the sweep behind Table 1 and Table D.1, and the
        sparse-prior grid behind Table D.3.
"""
import glob
import os
import sys

import pandas as pd

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT    = os.path.join(ROOT, "output", "synthetic", "factor_model")
SUMM   = os.path.join(ROOT, "summary", "synthetic")

# (exploded per-cell directory, packed file that ships). The source lives under output/
# with the rest of the run output; the destination sits beside the generator that reads
# it, because that is what a clone gets. These are NOT the same directory, and writing
# the pack beside its source -- which this script used to do -- leaves the shipped copy
# untouched and silently stale.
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
