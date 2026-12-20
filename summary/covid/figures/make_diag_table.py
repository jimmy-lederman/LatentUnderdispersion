# The Section 7.2 appendix MCMC diagnostics table (Table E.4), built from the CSV that
# summary/covid/summarize_covid.jl writes.
#
#   python3 summary/covid/figures/make_diag_table.py
#
# Computing the numbers is an hour-long pass over the 120-cell grid; choosing the columns is
# a formatting decision. They are separate programs for that reason -- change COLUMNS below
# and re-run this, and the table is rebuilt in a second without touching the cluster.
#
# Reads  draft/tables/covid_diagnostics_k3.csv   (written by summarize_covid.jl)
# Writes draft/tables/covid_diagnostics_k3.tex   (tabular only, per the draft convention)

import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
SRC = os.environ.get("SRC", os.path.join(ROOT, "draft", "tables",
                                         "covid_diagnostics_k3.csv"))
OUT = os.environ.get("OUT", os.path.join(ROOT, "draft", "tables",
                                         "covid_diagnostics_k3.tex"))

# (csv field, column header, decimals, is_percent). An empty field prints as a dash, which
# is what the fixed-order rows get for D: it is pinned there, not estimated.
# Each cell-level quantity is reported as a central summary AND a worst case, the
# convention shared with Tables D.1 and E.1. A single number cannot carry the claim: the
# median cell's Rhat sits near 1.01 here while the worst cell runs far above it, and
# printing only one of the two invites a blanket statement the other column contradicts.
COLUMNS = [
    ("s_per_1k",         r"s/1k it",                        0, False),
    ("mu_rhat",          r"$\widehat{R}$",                  3, False),
    ("mu_rhat_max",      r"$\widehat{R}_{\max}$",           3, False),
    ("mu_essbulk",       r"ESS$_{\mathrm{bulk}}$",          0, False),
    ("mu_essbulk_min",   r"ESS$_{\mathrm{bulk}}^{\min}$",   0, False),
    ("mu_esstail",       r"ESS$_{\mathrm{tail}}$",          0, False),
    ("mu_essbulk_per_s", r"ESS$_{\mathrm{bulk}}$/s",        4, False),
    ("d_rhat",           r"$\widehat{R}$",                  3, False),
    ("d_essbulk",        r"ESS$_{\mathrm{bulk}}$",          0, False),
]
# how many of the columns above belong to each spanner, in order
GROUPS = [(r"fitted mean $\mu_{i,t}$", 6), (r"inferred order $D_{i,t}$", 2)]


def fmt(value, decimals, is_percent):
    if value is None or value.strip() == "":
        return "---"
    try:
        x = float(value)
    except ValueError:
        return "---"
    s = f"{x:.{decimals}f}"
    return s + r"\%" if is_percent else s


def main():
    if not os.path.isfile(SRC):
        raise SystemExit(f"missing {SRC}\nRun summarize_covid.jl over the grid first.")
    with open(SRC, newline="") as fh:
        raw = list(csv.reader(fh))
    header, raw = raw[0], raw[1:]
    # The model labels are LaTeX and contain commas ($D_{i,t}$), so a label written
    # without quotes splits across fields. Earlier versions of the emitter did that.
    # Everything after the label is numeric, so the overshoot tells us where it ended.
    rows = []
    for rec in raw:
        if not rec:
            continue
        extra = len(rec) - len(header)
        if extra > 0:
            rec = [",".join(rec[:extra + 1])] + rec[extra + 1:]
        rows.append(dict(zip(header, rec)))
    if not rows:
        raise SystemExit(f"{SRC} has no data rows")

    # A column the CSV does not carry at all is DROPPED, not printed as a row of dashes.
    # mu_rhat_max/d_rhat_max were added to summarize_covid.jl after the K = 3 grid was
    # summarized, and the grid's per-cell draws live on the cluster, so until that pass is
    # re-run the file has every other column and not those. Dropping keeps the table honest
    # and turns the column on by itself once the CSV gains it -- no edit here.
    columns = [c for c in COLUMNS if c[0] in header]
    groups, dropped, at = [], [c[0] for c in COLUMNS if c[0] not in header], 1
    for title, width in GROUPS:
        kept = sum(1 for c in COLUMNS[at:at + width] if c[0] in header)
        at += width
        kept and groups.append((title, kept))
    if dropped:
        print(f"note: {', '.join(dropped)} absent from the CSV; those columns are omitted")

    # the first column is the model label, then one r per numeric column.
    # @{} trims the outer column padding and tabcolsep is tightened: at ten columns the
    # default 6pt on both sides of every column overruns the text block by about 17pt.
    # This is the whole of the fit -- no number is rounded away to make the table narrower.
    spec = "@{}l" + "r" * len(columns) + "@{}"
    spanner, rules, first = [" "], [], 3     # column 1 is the label, 2 is s/1k it
    for title, width in groups:
        spanner.append(r"\multicolumn{%d}{c}{%s}" % (width, title))
        rules.append(r"\cmidrule(lr){%d-%d}" % (first, first + width - 1))
        first += width

    lines = [r"{\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{%s}" % spec, r"\toprule",
             " & & " + " & ".join(spanner[1:]) + r" \\",
             "".join(rules),
             "model & " + " & ".join(h for _, h, _, _ in columns) + r" \\",
             r"\midrule"]
    width = max(len(r["model"]) for r in rows)
    for r in rows:
        cells = [fmt(r.get(f), d, p) for f, _, d, p in columns]
        lines.append(f"{r['model']:<{width}} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}"]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {os.path.relpath(OUT, ROOT)}  ({len(rows)} rows, {len(columns)} columns)")


main()
