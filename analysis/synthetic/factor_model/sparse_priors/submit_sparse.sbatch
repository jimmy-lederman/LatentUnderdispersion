#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --job-name=sparse_prior
#SBATCH --array=1-10%10
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8000
#SBATCH --time=04:00:00
#SBATCH --partition=general
# PIN THE HARDWARE. Table D.3 reports wall-clock -- seconds per 1000 iterations and
# ESS/s -- so a cell that lands on a faster node reads as a faster sampler. Unpinned,
# the spread between node classes here exceeds the spread between the samplers being
# compared, which is the same reason the Section 7.1 campaign pins a40 and the Section
# 7.2 one refuses to report timing at all. a100 is the class with the most nodes on
# this partition (9), so the array still fills.
#SBATCH --constraint=a100
#SBATCH --output=logs/sp_%a_%j.out
#SBATCH --error=logs/sp_%a_%j.err
#SBATCH --mail-user=jlederman@uchicago.edu
#SBATCH --mail-type=END,FAIL
# ============================================================
# Sparse-prior computational-cost grid, design B:
#   2 datasets x 5 models x 6 concentrations x 25 seeds = 1500 cells
#   SparsePois   (Y mean 1.8, 69% zeros) matches the Section 6.3 count level
#   SparsePoisHi (Y mean 6.0, 60% zeros) tests whether STAR's collapse is just
#                a low-count effect
#   4 chains x 5000 after 5000 warmup, matching the Section 6.3 sweep
#   a FRESH dataset per seed (data/SparsePois_Y_<seed>.csv), so the spread
#   reported is over datasets, not over heldout masks of one matrix
#   MedPois at Dmax = 9 with the current pmf-recurrence arithmetic
#
# ESS/s is budget-invariant (ESS and wall-clock both scale with draws), so the
# headline comparison is unaffected by the shorter budget; the CONVERGENCE claim
# is not, and the superseded 384k-sweep grid in results/ is what showed STAR
# converging at a = 0.01. Report R-hat beside ESS/s at low a rather than reading
# those rows as clean.
#
# ~8 CPU-hours total, ~150 cells and ~50 min per task.
#
# Submit from this directory: sbatch submit_sparse.sbatch
# Completed cells are skipped, so resubmission after failures is safe.
# ============================================================

set -u
# OpenBLAS sizes its pool from the NODE's core count, not the cgroup: measured
# 32 threads against 2 visible cores, turning a 4 s cell into >900 s. This cost
# an entire 12-hour sweep earlier in the project.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export JULIA_CPU_TARGET="generic;znver3,clone_all"
# The home quota (50G) fills and Pkg then dies on an mkpidlock/open_exclusive
# error. Keep the writable depot on scratch, with $HOME/.julia read-only behind it.
export JULIA_DEPOT_PATH="/net/scratch/jlederman/julia_depot:$HOME/.julia"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs results_b

echo "=== task ${SLURM_ARRAY_TASK_ID} on $(hostname), $(date) ==="
"$HOME/.juliaup/bin/julia" --project=../../../.. --threads=1 \
    run_task_sparse.jl "${SLURM_ARRAY_TASK_ID}" 10
echo "=== task ${SLURM_ARRAY_TASK_ID} done $(date) ==="
