#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --job-name=factor250
#SBATCH --array=1-19%19
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8000
#SBATCH --time=12:00:00
#SBATCH --partition=general
#SBATCH --output=logs/factor_%a_%j.out
#SBATCH --error=logs/factor_%a_%j.err
#SBATCH --mail-user=jlederman@uchicago.edu
#SBATCH --mail-type=END,FAIL
# ============================================================
# Section 6.3 production run: 4 datasets x 8 models x 250 seeds = 8000 cells.
#
# EXTENSION TO 250 SEEDS. Seeds 1-100 are already in results/ from the earlier
# campaign and are skipped by the isfile guard below, so this submission does
# ~4800 new cells (150 fresh masks per dataset x model), not 8000. The four data
# matrices are fixed CSVs; `seed` sets only the heldout mask and the chain init
# seeds, so extending the seed range is a pure addition -- no existing cell is
# invalidated and the two batches pool directly.
#
# 21 array tasks, all 21 running at once (%21): the cluster's cap is 24
# concurrent jobs, the flights campaign holds 2, and one slot is deliberately
# left free. Round-robin via run_task.jl: task j runs ORDER[j], ORDER[j+21],
# ... = 380-381 cells each, sequentially, in ONE Julia process (packages load
# once, not per cell). About 152 of those are already done and skip instantly,
# leaving ~229 new cells per task. The completed sweep averaged 18 s/cell
# (MedNB worst at ~94 s), and ORDER is shuffled so the slow models spread evenly
# across tasks, so expect ~1-3 h per task -- well inside the 12 h wall.
#
# Chosen over submit_5nodes.sh (one job per A40 node) because at submission
# time only g006-g009 were idle -- g003/g004 were fully allocated at load ~50.
# Four nodes means 800 cells each, ~9-27 h, which overruns the wall. The
# one-node-per-job design existed to keep seconds-per-fit comparable across
# models, but the timing column now comes from submit_timing.sbatch on a single
# pinned node, and fits/ESS/R-hat are hardware-independent -- so the sweep does
# not need homogeneous hardware and can use whatever capacity is free.
#
# Cell -> (dataset, model, seed):
#   seed  = (cell-1) % 250 + 1
#   model = MODELS[((cell-1) / 250) % 8]
#   ds    = DATASETS[(cell-1) / 2000]
#
# One-time setup on the cluster (from the repo root):
#   julia --project=. -e 'import Pkg; Pkg.instantiate(); Pkg.precompile()'
#   mkdir -p revision2_experiments/star_nonneg/cluster/logs
# Submit from this directory:  sbatch submit_array.sbatch
# Completed cells are skipped, so resubmission after failures is safe.
# ============================================================

set -u
# OpenBLAS sizes its thread pool from the node's physical core count, not the
# cgroup: measured 32 BLAS threads against 2 visible cores, turning a 4 s cell
# into >900 s. Julia's own threads are already 1; this is the separate BLAS pool.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

NJOBS=19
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
"$HOME/.juliaup/bin/julia" --project=../../../.. --threads=1 run_task.jl "$TASK_ID" "$NJOBS"

echo "=== Job ${TASK_ID} complete: $(date) ==="
