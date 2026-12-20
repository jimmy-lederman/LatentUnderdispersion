#!/usr/bin/env python3
"""Generate the Section 6.3 LaTeX tables directly from the per-cell experiment
output. Nothing is transcribed by hand, so the paper cannot drift from the runs.

Inputs (per-cell CSVs, one row each, 3200 cells = 4 datasets x 8 models x 100 seeds):
  results_b/     one row per cell: info rate, timing, bulk/tail ESS and
                 rank-normalized Rhat, all written by run_task_b.jl via cell_lib.jl
  results_diag/  bulk/tail ESS and rank-normalized Rhat            (recompute_diag.jl)

Outputs (tabular environments only -- wrap \\caption/\\label yourself):
  tables/inforate.tex     Table 1
  tables/diagnostics_mu.tex, _loglik.tex, _timing.tex   Appendix D (wide layout)
  tables/diagnostics.tex  Appendix D, single stacked table (--diag-layout tall)

Usage:  python3 make_tables.py [--bold {paired,se}] [--tol T]

SIGN CONVENTION. Julia's evaluateInfoRate() (helper/MatrixMF.jl) returns the
mean heldout log predictive density -- it does NOT negate, despite the name --
so the `inforate` column of results/*.csv is negative and higher is better.
That is exactly the quantity 6_1_intro.tex now calls LPPD-bar (Eq.
eq:inforate), so NOTHING IN THIS FILE NEGATES ANY MORE. The draft previously
defined an information rate IR = -LPPD/n -- positive, nats of surprise, lower
better -- and the final row negated to report it; that terminology is gone,
the row prints LPPD-bar directly, and its values are now negative.

NAMING. The body of the table is a paired DIFFERENCE against the best model,
which 6_1_intro.tex calls Delta-LPPD-bar; it used to be called information
gain. The two are the same number under a renaming, so no value changed with
the relabel -- only the final row's sign did.

BOLDING. Referee 1 point (d) objected that the old text read an ordering off
differences well inside the noise, so the rule is explicit and stated in the
caption. Every model sees the SAME heldout mask at a given seed, so model
differences are PAIRED and the paired interval is much tighter than the
unpaired one -- on NB data MedNB sits 0.004 +/- 0.002 behind NB, resolvable
only because of the pairing.

  --bold paired (default)  bold the best, plus any model whose paired 95%
                           interval against the best covers 0, i.e. genuinely
                           indistinguishable given 250 replicates.
  --bold se                bold the best, plus any model whose unpaired
                           mean +/- 2 SE interval overlaps the best's. This
                           is what the submitted table effectively did; it is
                           more generous and ignores the pairing.
  --tol T                  additionally bold anything within T nats of the
                           best regardless of significance. DEFAULT 0 (off).
                           It existed to stop equal-PRINTED values from being
                           typeset differently, but Table 1 now prints the gap
                           itself, so a reader sees a 0.009-nat shortfall
                           whether or not it is bold. Leaving it on would put a
                           visible arbitrary cut at the threshold: MedNB is
                           -0.009 +/- 0.001 on NB data and -0.013 +/- 0.002 on
                           Poisson data, and both intervals exclude zero.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# The exploded per-cell sweeps live under output/, with every other run output. The PACKED
# one-file-per-sweep CSVs stay here beside the script, because those are what the
# repository ships and what a clone without the sweeps reads. SWEEPDIR overrides.
SWEEP = os.environ.get("SWEEPDIR", os.path.join(
    HERE, "..", "..", "..", "output", "synthetic", "factor_model"))
# Working copies of each tabular. The ones that matter are installed into draft/tables/
# below; these go under output/ so the script directory holds only code and the packed
# results the repository ships.
OUT = os.path.join(SWEEP, "tables")

# Tables are written to tables/ (build output) and ALSO copied straight into the
# draft, so the paper cannot drift from the runs. The draft files are pure
# tabular environments -- the \caption/\label live in the surrounding float in
# 6_3_factormodel.tex / D_sectionSimulation.tex, so overwriting is safe.
# Anything not listed here has no home in the draft yet and is only written to
# tables/; --no-draft skips the copy entirely.
DRAFT = os.path.join(HERE, "..", "..", "..", "draft", "tables")

# --design selects which campaign to read:
#   A  results/     250 train/test splits of ONE fixed matrix per DGP
#   B  results_b/   250 freshly drawn datasets (gen/make_datasets.R, not shipped)
# Only ONE of these goes in the paper, but both are always written to tables/
# under a design-suffixed name so they can be compared before choosing. The
# draft copy is overwritten by whichever --design is passed, so the paper
# always carries exactly one Table 1.
# Design A is the submitted (revision-1) sweep. Its driver scripts and its per-cell results
# are not in this tree -- only design B is, which is what the paper reports -- so --design A
# works solely if you point SWEEPDIR at an archive that still has the A sweeps.
# Design C is the revision-2 staircase: Theta's three supports overlap (1-11, 6-18,
# 14-20+1-6) and all four DGPs share one Theta base shape. Its cells carry the
# diagnostics in the same row, so both slots point at the one directory.
RESULTS_DIR = {"A": ("results", "results_diag"),
               "B": ("results_b", "results_b_diag"),
               "C": ("results_stair", "results_stair")}

# Every table in the paper lives in draft/tables/, one file per table, holding the tabular
# environment and nothing else -- the float, caption and label stay in the section that
# \input's it. These are the names the sections use.
DRAFT_MAP = {
    "inforate.tex":           "factor_inforate.tex",
    "diagnostics.tex":        "factor_diagnostics.tex",      # --diag-layout tall
    "diagnostics_mu.tex":     "factor_diagnostics_mu.tex",   # --diag-layout wide
    "diagnostics_loglik.tex": "factor_diagnostics_loglik.tex",
    "diagnostics_timing.tex": "factor_diagnostics_timing.tex",
}

# columns ordered by dispersion, matching the submitted Table 1
DATASETS = [("GC", r"GC $(\mathbb{D}[Y] \approx .33)$"),
            ("CMP", r"CMP $(\mathbb{D}[Y] \approx .5)$"),
            ("Poisson", r"Poisson $(\mathbb{D}[Y] = 1)$"),
            ("NB", r"NB $(\mathbb{D}[Y] = 4)$")]

MODELS = [("poisson", "Poisson"),
          ("medpois", "MedPois"),
          ("nb", "NB"),
          ("mednb", "MedNB"),
          # "STAR-G" (Gaussian factor priors), not "STAR": referee 2 point 2 asked
          # that the author-specified variant be described as one STAR
          # specification rather than "the" STAR model. Matches the text in
          # 6_3_factormodel.tex, which already says STAR-G throughout.
          ("star_id", r"STAR-G \,\,$g(x)=x$"),
          ("star_sqrt", r"STAR-G \,\,$g(x)=\sqrt{x}$"),
          ("starnnf_id", r"STAR-NN \,\,$g(x)=x$"),
          ("starnnf_sqrt", r"STAR-NN \,\,$g(x)=\sqrt{x}$")]


# Columns both tables need. cell_lib.jl writes all of them; a sweep run before the
# diagnostics were folded into the cell writes the older essmu_med/rhatmu_max set instead.
REQUIRED = ["inforate", "time_s", "essmu_bulk_med", "essmu_bulk_min",
            "essmu_tail_med", "rhatmu_rank_med", "rhatmu_rank_max",
            "essll_bulk", "essll_tail", "rhatll_rank"]


def exploded_dir(subdir):
    """The per-cell directory for a sweep, or None.

    Sweep output under output/ is sometimes carried in a `.nosync` directory so macOS
    does not upload it to iCloud, so a sweep can be present under either name. Both are
    checked and the fuller one wins: a partially-fetched copy of a sweep sitting beside
    the complete one must not be what the tables get built from. The name in RESULTS_DIR
    stays the plain one, because that is also the name of the packed file that ships.
    """
    cands = [(len(glob.glob(os.path.join(SWEEP, d, "*.csv"))), d)
             for d in (subdir, subdir + ".nosync")]
    n, d = max(cands)
    return d if n else None


def load(subdir):
    found = exploded_dir(subdir)
    files = glob.glob(os.path.join(SWEEP, found, "*.csv")) if found else []
    if files:
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        # Presence of the column is NOT enough, and testing only that is how this went
        # wrong. A directory can hold cells from BOTH schemas -- the arms re-run after the
        # diagnostics were folded into the cell carry essmu_bulk_*, the ones that were not
        # re-run carry the older essmu_med -- and concat takes the UNION of the columns,
        # filling the old rows with NaN. Every REQUIRED name is then present, the guard
        # passes, and the table comes out with a nan in every cell of every arm that
        # predates the merge. Require the column to be populated, not merely to exist.
        absent = [c for c in REQUIRED if c not in df.columns]
        holes = [c for c in REQUIRED if c in df.columns and df[c].isna().any()]
        if not absent and not holes:
            return df
        why = ("missing " + ", ".join(absent)) if absent else ""
        if holes:
            n = int(df[holes[0]].isna().sum())
            why += ("; " if why else "") + \
                   f"{n} of {len(df)} rows have no {', '.join(holes[:3])}"
        print(f"note: {found}/ cannot answer for the diagnostics ({why}); "
              f"using the packed {subdir}.csv instead", file=sys.stderr)
    # Packed form. A sweep is 8000 one-row CSVs and the three design-B sweeps together are
    # 24,000 files, which is not a reasonable thing to put in a repository a reviewer has to
    # clone. summary/pack_results.py concatenates each sweep into <subdir>.csv -- identical
    # rows and columns, just one file -- and that is what is tracked. The exploded directory
    # still wins when it is present, so nothing changes on a machine that ran the sweep.
    packed = os.path.join(HERE, subdir + ".csv")
    if os.path.isfile(packed):
        return pd.read_csv(packed)
    sys.exit(f"no CSVs in {subdir}/ and no packed {subdir}.csv -- run the sweep first")


def check_complete(df, name):
    n = df.groupby(["dataset", "model"]).size()
    if n.min() != n.max():
        print(f"WARNING {name}: uneven replicates, {n.min()}-{n.max()} per cell",
              file=sys.stderr)
    return n.min()


def bold_set(sub, rule, tol):
    """Which models to bold in one dataset column. sub is indexed by seed.

    Operates on the raw heldout log density (higher is better), NOT on the
    negated value printed in the table. Highest log density == lowest IR, so
    the model selected here is still the one whose printed IR is smallest.
    """
    means = sub.mean()
    best = means.idxmax()                       # log density: higher is better
    keep = {best}
    for m in means.index:
        if m == best:
            continue
        if tol > 0 and (means[best] - means[m]) <= tol:
            keep.add(m)
            continue
        if rule == "paired":
            d = (sub[m] - sub[best]).dropna()
            half = 2.0 * d.std(ddof=1) / np.sqrt(len(d))
            if abs(d.mean()) <= half:           # interval covers 0
                keep.add(m)
        else:                                   # unpaired interval overlap
            n_m, n_b = sub[m].count(), sub[best].count()
            h_m = 2.0 * sub[m].std(ddof=1) / np.sqrt(n_m)
            h_b = 2.0 * sub[best].std(ddof=1) / np.sqrt(n_b)
            if means[m] + h_m >= means[best] - h_b:
                keep.add(m)
    return keep


def inforate_table(df, rule, tol):
    """Table 1: information gain relative to the BEST model in each column.

    Why IG-vs-best rather than IR with a marginal SE. Every model sees the same
    250 datasets and the same masks, so the across-dataset spread (+/-0.010 to
    +/-0.041 nats) is dominated by dataset difficulty, which is COMMON to all
    models and cancels in a comparison. Printing that marginal SE next to a
    paired bolding rule let cells whose intervals overlapped be typeset
    differently -- on GC, MedPois 0.987 +/- 0.012 and STAR-NN 1.004 +/- 0.012
    overlap, yet their paired gap is 0.017 +/- 0.004 and plainly separated.
    Reporting the paired difference makes the printed interval the one the
    bolding actually uses, so the two can no longer disagree.

    IG = IR_best - IR_model, following the definition in Section 6.1, so values
    are <= 0 and higher is better. The final row carries the best model's
    absolute IR with its marginal SE, which the IG view would otherwise lose.
    """
    piv = df.pivot_table(index=["dataset", "seed"], columns="model",
                         values="inforate")

    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"$\Delta\shortoverline{\textrm{LPPD}}$ vs.\ best ($\uparrow$) & "
         + " & ".join(h for _, h in DATASETS) + r" \\", r"\midrule"]
    width = max(len(lbl) for _, lbl in MODELS)
    for key, lbl in MODELS:
        row = []
        for ds, _ in DATASETS:
            sub = piv.loc[ds]
            best = sub.mean().idxmax()
            d = (sub[key] - sub[best]).dropna()
            ig, n = d.mean(), len(d)
            hw = 2.0 * d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
            if key == best:
                row.append(r"$\boldsymbol{0.000}$")
                continue
            # -0.0000 must not print as "-0.000"
            if abs(ig) < 5e-4:
                ig = 0.0
            bold = (tol > 0 and abs(ig) <= tol) or abs(ig) <= hw
            # Suppress "+/- 0.000". A paired SE below half a millinat carries no
            # information at the printed precision, and showing it next to the
            # reference cell's bare 0.000 made two equivalent zeros look like
            # different kinds of quantity.
            body = (f"{ig:.3f}" if f"{hw:.3f}" == "0.000"
                    else f"{ig:.3f} \\pm {hw:.3f}")
            row.append((r"$\boldsymbol{" + body + "}$") if bold else f"${body}$")
        L.append(f"{lbl:<{width}} & " + " & ".join(row) + r" \\")

    # absolute scale, which IG-vs-best alone would hide
    L.append(r"\midrule")
    ref = []
    for ds, _ in DATASETS:
        sub = piv.loc[ds]
        best = sub.mean().idxmax()
        v = sub[best]
        hw = 2.0 * v.std(ddof=1) / np.sqrt(v.count())
        # NOT negated. The row used to print the paper's IR = -LPPD and was
        # labelled accordingly; 6_1_intro.tex now defines the reported quantity
        # as LPPD-bar itself, higher better, so the values are negative here
        # where they used to be positive.
        ref.append(f"${v.mean():.3f} \\pm {hw:.3f}$")
    L.append(r"\emph{best model} $\shortoverline{\textrm{LPPD}}$ ($\uparrow$) & "
             + " & ".join(ref) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def diagnostics_wide(m):
    """Transposed layout: models are ROWS, datasets become column groups.

    The stacked version runs 36 body rows, which overflows a float. Here each
    table is 8 rows and 13 columns, so the same numbers fit comfortably. The
    two functionals and the timing become three small tables instead of one
    long one -- the alternative would be 17+ columns, which is worse.
    """
    short = {"GC": "GC", "CMP": "CMP", "Poisson": "Poisson", "NB": "NB"}

    def block(cols, fmts, aggs):
        spec = "l" + " rrr" * len(DATASETS)
        L = [r"\begin{tabular}{" + spec + "}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{3}{c}{" + short[d] + "}"
                                for d, _ in DATASETS) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i)
                     for i in range(len(DATASETS))),
             "model & " + " & ".join([" & ".join(cols)] * len(DATASETS)) + r" \\",
             r"\midrule"]
        for key, lbl in MODELS:
            cells = []
            for ds, _ in DATASETS:
                g = m[(m.dataset == ds) & (m.model == key)]
                cells += [f.format(a(g)) for f, a in zip(fmts, aggs)]
            L.append(f"{lbl} & " + " & ".join(cells) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(L)

    mu = block([r"ESS$_{\mathrm{bulk}}$", r"ESS$_{\mathrm{tail}}$",
                r"$\widehat{R}_{\max}$"],
               ["{:.0f}", "{:.0f}", "{:.3f}"],
               [lambda g: g.essmu_bulk_med.mean(),
                lambda g: g.essmu_tail_med.mean(),
                lambda g: g.rhatmu_rank_max.mean()])
    ll = block([r"ESS$_{\mathrm{bulk}}$", r"ESS$_{\mathrm{tail}}$",
                r"$\widehat{R}_{\max}$"],
               ["{:.0f}", "{:.0f}", "{:.3f}"],
               [lambda g: g.essll_bulk.mean(),
                lambda g: g.essll_tail.mean(),
                lambda g: g.rhatll_rank.mean()])

    T = [r"\begin{tabular}{l" + "r" * len(DATASETS) + "}", r"\toprule",
         "model & " + " & ".join(short[d] for d, _ in DATASETS) + r" \\",
         r"\midrule"]
    for key, lbl in MODELS:
        vals = [f"{(m[(m.dataset == ds) & (m.model == key)].time_s / 40).mean():.2f}"
                for ds, _ in DATASETS]
        T.append(f"{lbl} & " + " & ".join(vals) + r" \\")
    T += [r"\bottomrule", r"\end{tabular}"]

    return {"diagnostics_mu.tex": mu,
            "diagnostics_loglik.tex": ll,
            "diagnostics_timing.tex": "\n".join(T)}


def diagnostics_table(m):
    """All four data-generating processes in ONE tabular, separated by spanning
    section rows, so the appendix carries a single float rather than four.

    Takes the single sweep frame: since cell_lib.jl computes the diagnostics
    alongside the information rate, timing and ESS arrive on the same row and
    there is nothing to merge."""
    # Diagnostics are reported on the fitted means mu_ij only. The heldout
    # log-density columns were dropped: ell is a posterior mean of LOG densities
    # while the information rate is a log of posterior MEAN densities, so its ESS
    # never governed the precision of the reported quantity, and carrying a second
    # functional invited exactly that confusion.
    # ESS/s is named ESS_bulk/s and sits INSIDE the mu_ij rule. Unqualified "ESS/s"
    # did not say which of the two ESS columns it divided, and placing it outside the
    # \cmidrule read as though it were not a mu_ij quantity at all. s/1k iter stays
    # outside, being a cost rather than a property of mu_ij.
    # Each cell-level quantity is reported as a central summary AND a worst case,
    # the convention shared with Tables E.1 and E.4. A single number cannot carry
    # the claim: on this sweep the median R-hat never reaches 1.01 while the worst
    # entry reaches 1.065, and median ESS never drops below 1000 while the worst
    # entry reaches 263. Printing only one of the two invites a blanket statement
    # that the other column contradicts.
    out = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
           r" & & \multicolumn{6}{c}{fitted mean $\mu_{ij}$} \\",
           r"\cmidrule(lr){3-8}",
           # \widehat{R} headers are centred over their r-columns: the numbers below
           # are all 1.0xx and right-aligning leaves them visibly off-centre.
           r"model & s/1k iter & ESS$_{\mathrm{bulk}}$ & "
           r"ESS$_{\mathrm{bulk}}^{\min}$ & ESS$_{\mathrm{tail}}$ & "
           r"\multicolumn{1}{c}{$\widehat{R}$} & "
           r"\multicolumn{1}{c}{$\widehat{R}_{\max}$} & ESS$_{\mathrm{bulk}}$/s \\"]
    for n, (ds, head) in enumerate(DATASETS):
        s = m[m.dataset == ds]
        out.append(r"\midrule" if n == 0 else r"\midrule")
        out.append(r"\multicolumn{8}{l}{\emph{data generating process: "
                   + head + r"}} \\")
        out.append(r"\addlinespace[2pt]")
        for key, lbl in MODELS:
            g = s[s.model == key]
            # R-hat is a MEAN over datasets of each fit's worst entry. Taking a
            # max at both levels (as before) is an extreme value over
            # 250 x 400 = 100,000 R-hats: it only grows with more datasets, and
            # one pathological fit set the whole column (Poisson on NB data read
            # 1.534 while its median was 1.007). The mean is stable in the number
            # of datasets and reads as "the worst-mixing entry of a typical fit".
            #
            # ESS/s is a RATIO OF MEANS, not a mean of per-fit ratios, so that it
            # agrees with the ESS and s/1k columns a reader will divide. The two
            # differ materially where cost varies across datasets -- MedPois
            # infers D, giving 119 by mean-of-ratios against 73 by ratio-of-means.
            out.append(
                f"{lbl} & {(g.time_s / 40).mean():.2f} & "
                f"{g.essmu_bulk_med.mean():.0f} & "
                f"{g.essmu_bulk_min.mean():.0f} & "
                f"{g.essmu_tail_med.mean():.0f} & "
                f"{g.rhatmu_rank_med.mean():.3f} & "
                f"{g.rhatmu_rank_max.mean():.3f} & "
                f"{g.essmu_bulk_med.mean() / g.time_s.mean():.0f}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bold", choices=["paired", "se"], default="paired")
    ap.add_argument("--tol", type=float, default=0.0)
    ap.add_argument("--design", choices=["A", "B", "C"], default="A",
                    help="A: results/ (splits of one matrix). "
                         "B: results_b/ (fresh dataset per seed).")
    ap.add_argument("--no-draft", action="store_true",
                    help="write only to tables/, do not copy into the draft")
    ap.add_argument("--diag-layout", choices=["wide", "tall"], default="wide",
                    help="wide: models as rows, datasets as column groups "
                         "(8 rows, fits a float). tall: one stacked table, "
                         "36 rows, needs longtable or a full page.")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    res, res_diag = RESULTS_DIR[a.design]
    base = load(res)
    nrep = check_complete(base, res)
    print(f"[design {a.design}] {len(base)} cells from {res}/, {nrep} replicates "
          f"per (dataset, model); bold rule = {a.bold}, tol = {a.tol}",
          file=sys.stderr)

    tables = {"inforate.tex": inforate_table(base, a.bold, a.tol)}
    # The diagnostics come from the same rows as the information rate -- one sweep, one
    # file -- so there is no second frame to load and nothing to join on.
    if a.diag_layout == "wide":
        # wide emits one file per table so each can be its own float
        tables.update(diagnostics_wide(base))
    else:
        tables["diagnostics.tex"] = diagnostics_table(base)

    draft = os.path.normpath(DRAFT)
    if not a.no_draft and not os.path.isdir(draft):
        sys.exit(f"draft dir not found: {draft} (pass --no-draft to skip)")

    for name, body in tables.items():
        stem, ext = os.path.splitext(name)
        local = f"{stem}_{a.design}{ext}"          # e.g. inforate_A.tex
        with open(os.path.join(OUT, local), "w") as fh:
            fh.write(body + "\n")
        print(f"\n%%%%%%%% tables/{local} %%%%%%%%\n{body}")

        if a.no_draft:
            continue
        target = DRAFT_MAP.get(name)
        if target is None:
            print(f"  (no draft home for {name}; left in tables/ only)",
                  file=sys.stderr)
            continue
        with open(os.path.join(draft, target), "w") as fh:
            fh.write(body + "\n")
        print(f"  -> draft/sections_revison2/{target}", file=sys.stderr)


if __name__ == "__main__":
    main()
