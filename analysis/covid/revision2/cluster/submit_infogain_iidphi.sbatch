#!/bin/bash
#SBATCH --job-name=covidiid
#SBATCH --array=1-40%23
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16000
#SBATCH --time=12:00:00
#SBATCH --partition=general
# Same two exclusions as the eps = 0 grid, for the same reasons: n001 delivers only 3.7-4.7x
# parallel speedup against 4.9-6.8x elsewhere, which pushes a 9 h cell past the partition's
# hard 12 h ceiling; m001 failed 32 of 32 large HDF5 writes to /net/scratch.
#SBATCH --exclude=m001,n001
#SBATCH --output=logs/covidiid_%A_%a.out
#SBATCH --error=logs/covidiid_%A_%a.err
#SBATCH --mail-user=jlederman@uchicago.edu
#SBATCH --mail-type=END,FAIL
# ============================================================
# Does the gamma-Markov prior on phi earn its place? (Appendix E, Case Study II)
#
# This replaces the old model I / II ablation, which is being retired for three reasons: it
# was never requested by a referee in round 2 (the round-1 reviewers asked for the case
# studies to be SIMPLIFIED, which is what the ablation answered); every one of its models
# carries eps and Gamma-with-scale-move theta, so none is comparable to the current model
# without a rerun; and its model I -> II step changed TWO things at once (the Markov prior AND
# eps), so the reported 0.036 nats never cleanly tested either.
#
# 40 tasks = 2 arms x 5 masks x 4 chains:
#   arms   D = 0 (inferred) and D = 1 (the Poisson baseline), both with IIDPHI=1
#   masks  101..105, the same five forecasting splits as the eps = 0 grid
#   chains 1..4
#
# Each arm pairs against the SAME arm in output/covid/infogain_eps0, which differs only in the
# phi prior. Every other setting below is byte-identical to submit_infogain_eps0.sbatch, so
# the comparison is the prior and nothing else. Both arms are run, not just D inferred: at
# D = 1 the comparison isolates the prior from the order-statistic likelihood, and at D
# inferred it tests the prior in the model the paper actually presents.
#
# WHY THE SAMPLER MOVES STAY ON. covid_final.jl used to document iid_phi as "test flag only;
# run with scale_move = false", because logprior_phi_row/_vec hard-coded the gamma-Markov
# prior and are called from scale_move!. Since DIRICHLET=0 here, scale_move is ON, so that
# caveat would have made this arm sample the WRONG POSTERIOR silently. Both functions now
# branch on iid_phi (30 Oct 2026), so the moves are valid under either prior and the two arms
# share identical sampler machinery. That parity matters more than usual: the held-out score
# pools chains by logsumexp, which rewards whichever arm mixes worse, so an arm handicapped on
# mixing would look better than it is. See revision2_experiments/covid/FINDINGS.md.
#
# WHAT THIS METRIC CAN AND CANNOT SHOW. The mask holds out the last 10 days for ~20% of
# counties and leaves the other 80% observed throughout, so phi_{k,t} is identified at every t
# from cross-sectional information and no temporal extrapolation is needed. A small gain is
# therefore the EXPECTED result and should be read as "the temporal prior costs nothing here",
# not as the justification for it. The prior's real purpose is forecasting past t = M, which
# this mask never asks for and which the iid model cannot do at all (forecast() in
# covid_final.jl now asserts against it).
#
# Submit from this directory:  sbatch submit_infogain_iidphi.sbatch
# ============================================================
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./configs.sh
REPO=../../../..

export JULIA_NUM_THREADS=${CPUS}
export OPENBLAS_NUM_THREADS=1

# --- identical to submit_infogain_eps0.sbatch, except IIDPHI ------------------------
export COLLAPSED=1
export KFAC=5
export QDIM=1
export CPHI=100          # unused by the prior under IIDPHI; kept so metadata matches
export ATHETA=1.0
export DIRICHLET=0       # Gamma theta with the scale move -- the paper's parameterisation
export ANNEAL=0
export NMFINIT=0
export THIN=1
export HOTHIN=10
export FULLSURF=1
export THETAFULL=1
export EPS=0
export BURNIN=3000
export CKPT_EVERY=2000
NSWEEPS=6000
# --- the one thing that differs ----------------------------------------------------
export IIDPHI=1          # iid phi_{k,t} ~ Gamma(1, 1) instead of the gamma-Markov chain

# --- the three things that vary across the grid ------------------------------------
DLIST=(0 1)
MASKS=(101 102 103 104 105)
i=$((SLURM_ARRAY_TASK_ID - 1))
CHAIN=$(( i % 4 + 1 ))
MASK=${MASKS[$(( (i / 4) % 5 ))]}
DVAL=${DLIST[$(( i / 20 ))]}

export DFIX=${DVAL}
export MASKSEED=${MASK}

SCRATCHDIR=/net/scratch/$USER/orderstats/infogain_iidphi/D${DVAL}_mask${MASK}
export DURABLEDIR="$(cd "$REPO" && pwd)/output/covid/infogain_iidphi/D${DVAL}_mask${MASK}"
mkdir -p "$SCRATCHDIR" "$DURABLEDIR"
OUT="$DURABLEDIR/summary_chain${CHAIN}.jld"

echo "=== covid iid-phi: D=${DVAL} mask=${MASK} chain=${CHAIN} (task ${SLURM_ARRAY_TASK_ID}), job ${SLURM_JOB_ID:-local}, $(date)"
echo "=== host $(hostname), cpus ${CPUS}, threads ${JULIA_NUM_THREADS}, openblas ${OPENBLAS_NUM_THREADS}"
echo "=== scratch ${SCRATCHDIR}  durable ${DURABLEDIR}"

if [ -s "$OUT" ]; then
  echo "=== $OUT already complete, nothing to do"
  exit 0
fi

"$JULIA" --project=$REPO --threads=${CPUS} --gcthreads=1 \
    "$REPO/revision2_experiments/covid/cluster/run_diag_chain.jl" \
    "$CHAIN" "$NSWEEPS" "$SCRATCHDIR"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "=== JULIA FAILED (exit ${rc}): D=${DVAL} mask=${MASK} chain=${CHAIN}"
  exit "$rc"
fi
if [ ! -s "$OUT" ]; then
  echo "=== NO DURABLE OUTPUT WRITTEN: D=${DVAL} mask=${MASK} chain=${CHAIN}"
  exit 1
fi
echo "=== D=${DVAL} mask=${MASK} chain=${CHAIN} finished $(date)"
