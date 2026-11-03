#!/bin/bash
#SBATCH --job-name=covidsum
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64000
#SBATCH --time=03:00:00
#SBATCH --partition=general
#SBATCH --exclude=m001,n001
#SBATCH --output=logs/covidsum_%j.out
#SBATCH --error=logs/covidsum_%j.err
# ============================================================
# Compile the Section 7.2 tables from a finished info-gain grid.
#
# This exists as a script rather than an `sbatch --wrap=...` one-liner because --wrap runs the
# body under /bin/sh, where `source` does not exist: the first attempt died in under a second
# with "source: not found" and exit 127, having written an empty output file that looked for
# all the world like a job still starting up.
#
# Submit from revision2_experiments/covid/cluster/ so ./configs.sh resolves -- the same trap
# that killed array 2258405.
#
#   sbatch run_summary.sbatch                      # eps = 0 grid (the paper's)
#   INFOGAINDIR=infogain sbatch run_summary.sbatch # the old eps = 0.5 grid
# ============================================================
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./configs.sh
REPO=../../../..

GRID="${INFOGAINDIR:-infogain_eps0}"
OUT="$(cd "$REPO" && pwd)/revision2_experiments/covid/summary_${GRID}.txt"

echo "=== host $(hostname), grid ${GRID}, julia ${JULIA}"
echo "=== cells present: $(find "$REPO/output/covid/${GRID}" -name 'summary_chain*.jld' | wc -l)/120"
echo "=== writing ${OUT}"

cd "$REPO"
INFOGAINDIR="${GRID}" "$JULIA" --project=. --threads=4 \
    analysis/covid/summarize_covid.jl > "$OUT"
rc=$?
echo "=== julia exit ${rc}, output $(wc -l < "$OUT") lines"
exit $rc
