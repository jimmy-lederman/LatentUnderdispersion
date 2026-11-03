#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --job-name=factorB250
#SBATCH --array=1-16%16
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8000
#SBATCH --time=12:00:00
#SBATCH --partition=general
#SBATCH --output=logs/factorB_%a_%j.out
#SBATCH --error=logs/factorB_%a_%j.err
#SBATCH --mail-user=jlederman@uchicago.edu
#SBATCH --mail-type=END,FAIL
# ============================================================
# Section 6.3 DESIGN B run: 4 datasets x 8 models x 250 seeds = 8000 cells.
#
# Unlike the design A campaign (tests/factor_model/submit_array.sbatch), `seed` here indexes a
# FRESHLY DRAWN dataset from gen/make_datasets.R, not just the heldout mask. So
# no cell carries over from design A -- all 8000 run -- and the reported SE
# becomes a sampling SE over datasets rather than Monte Carlo error over splits
# of one fixed matrix. Output goes to results_b/, never results/.
#
# Requires gen/data/ to be populated first:
#   Rscript gen/make_datasets.R 250 gen/data      (needs R + COMPoissonReg)
#
# Cell -> (dataset, model, seed):
#   seed  = (cell-1) % 250 + 1
#   model = MODELS[((cell-1) / 250) % 8]
#   ds    = DATASETS[(cell-1) / 2000]
#
# Submit from this directory:  sbatch submit_array_b.sbatch
# Completed cells are skipped, so resubmission after failures is safe.
# ============================================================

set -u
# OpenBLAS sizes its thread pool from the node's physical core count, not the
# cgroup: measured 32 BLAS threads against 2 visible cores, turning a 4 s cell
# into >900 s. Julia's own threads are already 1; this is the separate BLAS pool.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

NJOBS=16
TASK_ID=${SLURM_ARRAY_TASK_ID}

# Home is at its quota (a zero-byte touch fails), and Pkg writes usage logs and
# precompile caches into ~/.julia, so package loading dies there with a
# mkpidlock/open_exclusive error. Put the writable depot on scratch and keep the
# home depot second in the path, read-only, so already-installed packages are
# still found. Remove the first entry once home has room again.
export JULIA_DEPOT_PATH="/net/scratch/jlederman/julia_depot:$HOME/.julia"

# multi-target cache: login node (precompile host) and compute nodes have
# different CPU archs (znver3 rejection otherwise)
export JULIA_CPU_TARGET="generic;znver3,clone_all"

echo "=== Job ${TASK_ID} on $(hostname), start $(date) ==="

# one Julia process for ALL of this task's cells: packages load once
# (~minutes) instead of once per cell. Single-threaded for timing fairness
# (the original models use internal @threads, the STAR variants do not).
"$HOME/.juliaup/bin/julia" --project=../../../.. --threads=1 run_task_b.jl "$TASK_ID" "$NJOBS"

echo "=== Job ${TASK_ID} complete: $(date) ==="
