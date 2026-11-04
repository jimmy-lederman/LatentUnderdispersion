#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --job-name=sparse_a1
#SBATCH --array=1-5%5
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8000
#SBATCH --time=02:00:00
#SBATCH --partition=general
#SBATCH --output=logs/a1_%a_%j.out
#SBATCH --error=logs/a1_%a_%j.err
# ============================================================
# Re-run the a = c = 1 cells for the STAR-NN variants only.
#
# STARMFNNsparse.jl used to short-circuit BOTH :slice and :mh to the closed-form
# truncated-normal draw at a = 1, so that column reported the conjugate sampler under
# their names. Only :exact does that now, and these cells re-measure a = 1 with each
# sampler actually running. Validated on seed 1: the information rate is unchanged
# (-1.1182 closed form vs -1.1190 slice, -1.1161 MH), MH accepts every proposal and
# reproduces the conjugate ESS (2975 vs 2970), and slice gives up ~9% of it (2696).
#
# 3 STAR variants x 2 datasets x 25 seeds = 150 cells. The superseded closed-form cells
# are preserved in results_b_a1_closedform/.
# ============================================================
set -u
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export JULIA_CPU_TARGET="generic;znver3,clone_all"
export JULIA_DEPOT_PATH="/net/scratch/jlederman/julia_depot:$HOME/.julia"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs results_b

export MODELS="starnn_slice_sqrt,starnn_slice,starnn_mh_sqrt"
export ACS="1.0"

echo "=== task ${SLURM_ARRAY_TASK_ID} on $(hostname), $(date) ==="
"$HOME/.juliaup/bin/julia" --project=../../../.. --threads=1 \
    run_task_sparse.jl "${SLURM_ARRAY_TASK_ID}" 5
echo "=== task ${SLURM_ARRAY_TASK_ID} done $(date) ==="
