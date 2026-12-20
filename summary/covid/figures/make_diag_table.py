# Table E.4, formatted from draft/tables/covid_diagnostics_k3.csv.
#   python3 summary/covid/figures/make_diag_table.py

import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
SRC = os.environ.get("SRC", os.path.join(ROOT, "draft", "tables",
                                         "covid_diagnostics_k3.csv"))
OUT = os.environ.get("OUT", os.path.join(ROOT, "draft", "tables",
                                         "covid_diagnostics_k3.tex"))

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

    columns = [c for c in COLUMNS if c[0] in header]
    groups, dropped, at = [], [c[0] for c in COLUMNS if c[0] not in header], 1
    for title, width in GROUPS:
        kept = sum(1 for c in COLUMNS[at:at + width] if c[0] in header)
        at += width
        kept and groups.append((title, kept))
    if dropped:
        print(f"note: {', '.join(dropped)} absent from the CSV; those columns are omitted")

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
