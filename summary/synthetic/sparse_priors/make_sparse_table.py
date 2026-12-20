#!/usr/bin/env python3
"""Table D.3: the cost of losing conjugacy under sparse priors.

Usage: python3 make_sparse_table.py [--no-draft]
"""
import glob, os, re, sys
import pandas as pd

HERE = __file__.rsplit("/", 1)[0]
# Exploded per-cell grids live under output/, with every other run output; the PACKED
# one-file-per-grid CSVs stay here beside the script, because those are what ships.
SWEEP = os.environ.get("SWEEPDIR",
                       f"{HERE}/../../../output/synthetic/factor_model/sparse_priors")
DRAFT = f"{HERE}/../../../draft/tables/sparse_prior.tex"

MODELS = [
    ("poisson",           r"Poisson"),
    ("medpois",           r"MedPois"),
    ("starnn_slice_sqrt", r"STAR-NN slice"),
    ("starnn_mh_sqrt",    r"STAR-NN MH"),
]
ACS = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]
ITERS = 40000          # 4 chains x (5000 + 5000); asserted against the data below
DS = "SparsePois"      # the higher-count twin, SparsePoisHi, is described in the text

RHAT_COL = "rhat_max" if "--rhat-max" in sys.argv else "rhat_med"


def load():
    """The grid: one row per (dataset, model, concentration, seed).

    Exploded (one single-row CSV per cell, the restartable form a SLURM array writes)
    or packed by summary/pack_results.py, which is what the repository ships. The
    exploded directory wins when it is present. The filename fields the exploded branch
    parses out are redundant -- dataset, model, ac and seed are columns in every row --
    so the packed branch reads them straight off the frame.
    """
    rows = []
    files = glob.glob(f"{SWEEP}/results_b/*.csv")
    if files:
        for f in files:
            m = re.match(r"(SparsePois|SparsePoisHi)_(.+)_([0-9.]+)_(\d+)$", f.split("/")[-1][:-4])
            x = pd.read_csv(f)
            x["ds"], x["m"] = m.group(1), m.group(2)
            rows.append(x)
    else:
        packed = f"{HERE}/results_b.csv"
        if os.path.isfile(packed):
            x = pd.read_csv(packed)
            x["ds"], x["m"] = x["dataset"], x["model"]
            rows.append(x)
    if not rows:
        sys.exit(f"no result CSVs under {SWEEP}/results_b/ or packed beside {HERE}/")
    return pd.concat(rows)


def main():
    grid = load()
    want = {(DS, key, a) for key, _ in MODELS for a in ACS}
    missing = sorted(want - set(grid.groupby(["ds", "m", "ac"]).groups))
    if missing:
        sys.exit("missing cells: " + ", ".join(f"{m}@{a}" for _, m, a in missing))
    n = grid[[(ds, m, a) in want for ds, m, a in zip(grid.ds, grid.m, grid.ac)]] \
        .groupby(["ds", "m", "ac"]).size().unique()
    assert len(n) == 1, f"ragged grid: {n}"
    assert set(grid.iters.unique()) == {ITERS}, f"budget differs: {grid.iters.unique()}"

    x = grid[grid.ds == DS]

    def cell(key, a):
        c = x[(x.m == key) & (x.ac == a)]
        t = c.time_s.mean()
        return c.essmu_bulk.mean(), c[RHAT_COL].mean(), t, c.rhat_frac_bad.mean()

    def fmt_ess(v, rhat):
        return f"{v:,.0f}".replace(",", "") + (r"$^\dagger$" if rhat > 1.01 else "")

    BLOCKS = [
        (r"ESS$_{\mathrm{bulk}}$", lambda e, r, t, b: fmt_ess(e, r)),
        (r"$\widehat{R}$",         lambda e, r, t, b: r"$>\!10$" if r >= 10 else f"{r:.3f}"),
        (r"seconds per $1{,}000$ iterations",
                                   lambda e, r, t, b: f"{t / (ITERS / 1000):.2f}"),
        (r"ESS$_{\mathrm{bulk}}$ per second",
                                   lambda e, r, t, b: f"{e / t:.1f}" if e / t < 10 else f"{e / t:.0f}"),
    ]

    L = [r"\begin{tabular}{l" + "r" * len(ACS) + "}", r"\toprule",
         r"$a = c$ & " + " & ".join(rf"${a:g}$" for a in ACS) + r" \\"]
    for i, (title, f) in enumerate(BLOCKS):
        L.append(r"\midrule")
        L.append(rf"\multicolumn{{{1 + len(ACS)}}}{{l}}{{\emph{{{title}}}}} \\")
        L.append(r"\addlinespace[2pt]")
        for key, lab in MODELS:
            L.append(f"{lab:<15} & " + " & ".join(f(*cell(key, a)) for a in ACS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex = "\n".join(L) + "\n"

    print(tex)
    print(f"# {n[0]} replicates/cell; Rhat = {RHAT_COL}; "
          "timings as measured")
    if "--no-draft" not in sys.argv:
        open(DRAFT, "w").write(tex)
        print("-> draft/tables/sparse_prior.tex")


main()
