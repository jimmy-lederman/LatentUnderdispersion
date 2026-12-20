#!/usr/bin/env bash
# Regenerate every table in the revision-2 draft that has a generator.
#
#   bash reproduce/make_tables.sh [--no-draft]
#
# Every table in the paper is one file in draft/tables/ holding the tabular environment and
# nothing else; the float, caption and label stay in the section that \input's it. Each
# generator below overwrites its own files there, so the paper always carries exactly one
# version of each table. Pass --no-draft to the Python generators to print instead.
#
# Steps run strictly in sequence. Two concurrent Julia processes on this machine crawl, so
# do not be clever with &.
#
# A STEP THAT FAILS DOES NOT STOP THE REST. Most failures here mean "that campaign's output
# is not on this machine" rather than "the code is broken" -- the flights and COVID grids
# live on the cluster and have to be fetched first -- and a reviewer should still see
# everything the clone CAN produce. Failures are collected and listed at the end.
#
# What this does NOT do: figures. Four of them are assembled by hand and have no
# end-to-end script. See reproduce/MANIFEST.md.
set -uo pipefail

cd "$(dirname "$0")/.."
NO_DRAFT="${1:-}"

FACTOR=summary/synthetic/factor_model
SPARSE=summary/synthetic/sparse_priors
FAILED=()

step() {
  local title="$1"; shift
  echo
  echo "=============================================================="
  echo " $title"
  echo "=============================================================="
  if ! "$@"; then
    echo ">> FAILED: $title"
    FAILED+=("$title")
  fi
}

step "Dataset statistics quoted in the text" \
  julia --project=. summary/data_summary.jl

# DESIGN C, not B. Both designs write the same two files into draft/tables/, so the flag
# here decides what the paper carries. The revision-2 staircase (C) is what Section 6.3 and
# Appendix D report -- verified: --design C reproduces the draft's factor_inforate.tex and
# factor_diagnostics.tex byte for byte, and B does not. B is the superseded November sweep;
# running it here silently replaced both tables with numbers the paper does not claim, and
# reversed which model wins on GC.
step "Section 6.3 / Appendix D.1  (Table 1, Table D.1)" \
  python3 "$FACTOR/make_tables.py" --design C --diag-layout tall $NO_DRAFT

step "Appendix D.3  (Table D.3, sparse priors)" \
  python3 "$SPARSE/make_sparse_table.py" $NO_DRAFT

step "Section 6.2  (Tables recovery_poisson, recovery_negbin)" \
  julia --project=. summary/synthetic/recovery/summarize_recovery.jl

# The flights samples are 629 MB and live in a .nosync directory so macOS does not upload
# them to iCloud; it is still under output/, so the draft-write guard passes. Prefer it.
FLIGHTSDIR_DEFAULT=output/flights/revisionsamples
[ -d output/flights/revisionsamples.nosync ] && FLIGHTSDIR_DEFAULT=output/flights/revisionsamples.nosync

step "Section 7.1 / Table E.1  (flights_inforate, flights_compute)" \
  env FLIGHTSDIR="$PWD/$FLIGHTSDIR_DEFAULT" julia --project=. summary/flights/summarize_flights.jl

# Only the LAST grid run here leaves its tables in draft/tables/, so the paper's grid goes
# last. eps = 0.5 is run first for the robustness comparison in the printed output.
for d in infogain infogain_eps0; do
  step "Section 7.2 / Table E.2 + diagnostics CSV  (COVID, INFOGAINDIR=$d)" \
    env INFOGAINDIR="$d" julia --project=. summary/covid/summarize_covid.jl
done

# Table E.4 is two programs on purpose. Computing the diagnostics is an hour-long pass over
# the 120-cell grid and ends in covid_diagnostics_k3.csv; choosing and formatting the
# columns is a second's work on that CSV. Keeping them apart means the table can be
# recolumned without touching the cluster.
step "Section 7.2 / Table E.4  (COVID diagnostics, formatting)" \
  python3 summary/covid/figures/make_diag_table.py

# Table E.3 pairs two grids that differ only in the phi prior, so it has its own generator.
step "Appendix E / Table E.3  (COVID phi-prior comparison)" \
  julia --project=. summary/covid/make_prior_table.jl

echo
echo "=============================================================="
if [ ${#FAILED[@]} -eq 0 ]; then
  echo " all steps completed"
else
  echo " ${#FAILED[@]} step(s) did not complete:"
  for f in "${FAILED[@]}"; do echo "   - $f"; done
  echo
  echo " The usual cause is missing run output. The flights and COVID grids are produced on"
  echo " the cluster and have to be copied into output/ before their summarizers can run;"
  echo " the Section 6.2 grid runs locally via analysis/synthetic/run_recovery_*.jl."
fi
echo "=============================================================="
echo "Tables are written to draft/tables/. See reproduce/MANIFEST.md for the full mapping."
