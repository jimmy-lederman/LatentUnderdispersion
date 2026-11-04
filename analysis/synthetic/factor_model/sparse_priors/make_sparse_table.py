#!/usr/bin/env python3
"""Appendix D.3 table: the cost of losing conjugacy under sparse priors.

Reads the design-B grid (25 replicates per cell, 4 chains x 5000 after 5000 warmup,
nthin = 1, so ESS is out of 20,000 draws and each cell is 40,000 iterations).

LAYOUT. Four metric blocks stacked as spanning rows, concentrations across the columns --
the same idiom as the Section 6.3 tables. The transposed alternative (concentrations as
rows, four metrics per model) needs 17 columns and does not fit the text block.

Every row runs its OWN sampler at every concentration, a = c = 1 included. That needed a
fix and a re-run: STARMFNNsparse.jl used to short-circuit BOTH :slice and :mh to the
closed-form truncated-normal draw at a = 1, so that column reported the conjugate sampler
under their names. Only :exact does that now, and SLURM 1792592 re-measured the 150 a = 1
STAR cells with each kernel actually running (submit_a1.sbatch). The superseded cells are
kept in results_b_a1_closedform/.

NODE CORRECTION. That re-run landed on nodes faster than the main grid (SLURM 1792031),
which matters for the two wall-clock columns. MH at a = 1 accepts 100% of its proposals and
reproduces the conjugate ESS to within 0.1%, so its cost there is sampler-invariant and
serves as a hardware probe; the ratio of its new to old wall-clock puts the re-run at about
1.14x the per-core speed of the main grid. The a = 1 STAR timings are divided by that
factor so the row is internally comparable. The probe is conservative: the re-run's MH does
strictly MORE work per update than the closed form it is compared against (it proposes and
evaluates an accept ratio before accepting every time) and was still faster, so the true
hardware gap is at least this large and the correction understates the collapse. Pass
--raw-time to print uncorrected timings. ESS and Rhat are machine-independent and are never
touched by any of this.

Rhat is the per-fit MEDIAN over the 400 mu_ij entries, averaged over replicates -- NOT the
max, which is an extreme order statistic dominated by a few near-zero cells. Reporting the
distribution rather than the max is a decision recorded in sparse/PLAN.md. ESS_bulk is the
per-fit median over the same entries. ESS/s is a RATIO OF MEANS (mean ESS over mean
wall-clock), so that it agrees with the two columns a reader will divide, matching
cluster/make_tables.py.

usage: python3 make_sparse_table.py [--no-draft] [--closed-form-a1] [--raw-time] [--rhat-max]
"""
import glob, os, re, sys
import pandas as pd

HERE = __file__.rsplit("/", 1)[0]
# Exploded per-cell grids live under output/, with every other run output; the PACKED
# one-file-per-grid CSVs stay here beside the script, because those are what ships.
SWEEP = os.environ.get("SWEEPDIR",
                       f"{HERE}/../../../../output/synthetic/factor_model/sparse_priors")
DRAFT = f"{HERE}/../../../../draft/tables/sparse_prior.tex"

MODELS = [
    ("poisson",           r"Poisson"),
    ("medpois",           r"MedPois"),
    ("starnn_slice_sqrt", r"STAR-NN slice"),
    ("starnn_mh_sqrt",    r"STAR-NN MH"),
]
ACS = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]
ITERS = 40000          # 4 chains x (5000 + 5000); asserted against the data below
DS = "SparsePois"      # the higher-count twin, SparsePoisHi, is described in the text

CLOSED_FORM_A1 = "--closed-form-a1" in sys.argv
RAW_TIME = "--raw-time" in sys.argv
RHAT_COL = "rhat_max" if "--rhat-max" in sys.argv else "rhat_med"


def load():
    dirs = ["results_b", "results_b_a1_closedform"] if CLOSED_FORM_A1 else ["results_b"]
    rows = []
    for d in dirs + (["results_b_a1_closedform"] if not CLOSED_FORM_A1 else []):
        files = glob.glob(f"{SWEEP}/{d}/*.csv")
        if files:
            for f in files:
                m = re.match(r"(SparsePois|SparsePoisHi)_(.+)_([0-9.]+)_(\d+)$", f.split("/")[-1][:-4])
                x = pd.read_csv(f)
                x["ds"], x["m"], x["src"] = m.group(1), m.group(2), d
                rows.append(x)
            continue
        # Packed form, written by reproduce/pack_results.py: the 1500 + 150 single-row CSVs
        # of this grid concatenated into one file, which is what the repository ships. The
        # filename fields this loop parses out are all redundant -- dataset, model, ac and
        # seed are columns in every row as well -- so ds/m come straight off the frame and
        # src is the sweep the packed file is. The exploded directory still wins when it is
        # there, so a machine that ran the grid behaves exactly as before.
        packed = f"{HERE}/{d}.csv"
        if os.path.isfile(packed):
            x = pd.read_csv(packed)
            x["ds"], x["m"], x["src"] = x["dataset"], x["model"], d
            rows.append(x)
    if not rows:
        sys.exit(f"no result CSVs under {SWEEP}/ or packed beside {HERE}/")
    return pd.concat(rows)


def node_factor(d, ds):
    """New / old wall-clock for MH at a = 1: sampler-invariant there, so it reads hardware."""
    sel = lambda src: d[(d.ds == ds) & (d.m == "starnn_mh_sqrt") & (d.ac == 1.0)
                        & (d.src == src)].time_s.mean()
    new, old = sel("results_b"), sel("results_b_a1_closedform")
    return new / old if (new == new and old == old) else 1.0


def main():
    d = load()
    grid = d[d.src == ("results_b_a1_closedform" if CLOSED_FORM_A1 else "results_b")] \
        if CLOSED_FORM_A1 else d[d.src == "results_b"]
    want = {(DS, key, a) for key, _ in MODELS for a in ACS}
    missing = sorted(want - set(grid.groupby(["ds", "m", "ac"]).groups))
    if missing:
        sys.exit("missing cells: " + ", ".join(f"{m}@{a}" for _, m, a in missing))
    n = grid[[(ds, m, a) in want for ds, m, a in zip(grid.ds, grid.m, grid.ac)]] \
        .groupby(["ds", "m", "ac"]).size().unique()
    assert len(n) == 1, f"ragged grid: {n}"
    assert set(grid.iters.unique()) == {ITERS}, f"budget differs: {grid.iters.unique()}"

    off = 1.0 if (RAW_TIME or CLOSED_FORM_A1) else node_factor(d, DS)
    x = grid[grid.ds == DS]

    def cell(key, a):
        c = x[(x.m == key) & (x.ac == a)]
        t = c.time_s.mean()
        if key.startswith("starnn") and a == 1.0:
            t /= off                      # express on the main grid's hardware
        return c.essmu_bulk.mean(), c[RHAT_COL].mean(), t, c.rhat_frac_bad.mean()

    def fmt_ess(v, bad):
        # Dagger an ESS that is not a usable one: more than 5% of the 400 mu_ij entries
        # above Rhat 1.05, averaged over replicates.
        return f"{v:,.0f}".replace(",", "") + (r"$^\dagger$" if bad > 0.05 else "")

    BLOCKS = [
        (r"ESS$_{\mathrm{bulk}}$", lambda e, r, t, b: fmt_ess(e, b)),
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
          f"a=1 STAR timings {'RAW' if off == 1.0 else f'/{off:.3f} (node correction)'}")
    if "--no-draft" not in sys.argv:
        open(DRAFT, "w").write(tex)
        print("-> draft/tables/sparse_prior.tex")


main()
