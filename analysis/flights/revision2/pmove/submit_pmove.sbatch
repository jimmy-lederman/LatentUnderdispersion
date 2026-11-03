#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --job-name=pmove
#SBATCH --array=1-16%8
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=8000
#SBATCH --time=02:00:00
#SBATCH --partition=general
#SBATCH --output=logs/pm_%a_%j.out
#SBATCH --error=logs/pm_%a_%j.err
# ============================================================
# Can the MedNB logit(p) Metropolis move be dropped?
#
# 4 p-update variants x 4 chains, split 101, D = 9 FIXED (the identified spec):
#   conj        nothing special: the conjugate Beta update every sweep
#   initgriddy  Appendix D.2: griddy p for 250 sweeps, then the conjugate update alone
#   mh10        marginal RW-MH every 10th sweep   (what the August campaign ran)
#   slice1      slice sampling on logit(p) every sweep -- no proposal sd
#
# Judged on mu_k = r(1-p)/p, the functional that means the same thing in every model,
# and on the held-out log predictive density. Per-route p is secondary: it explains WHY a
# variant works, it is not what the paper claims.
# ============================================================
set -u
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export JULIA_CPU_TARGET="generic;znver3,clone_all"
export JULIA_DEPOT_PATH="/net/projects/schein-lab/jimmy/juliadepot:$HOME/.julia"

cd /net/projects/schein-lab/jimmy/LatentUnderdispersion
mkdir -p revision2_experiments/flights/pmove/logs

MODES=(conj initgriddy mh10 slice1)
i=$((SLURM_ARRAY_TASK_ID - 1))
MODE=${MODES[$((i / 4))]}
CHAIN=$((i % 4 + 1))

export MEDNB_P_MODE=$MODE
export MEDNB_INIT_GRIDDY=250

echo "=== task ${SLURM_ARRAY_TASK_ID}: mode $MODE chain $CHAIN on $(hostname), $(date) ==="
"$HOME/.juliaup/bin/julia" --project=. --threads=1 \
    analysis/flights/runflights_heldout.jl 101 "$CHAIN" 9 5 0
echo "=== done $(date) ==="
