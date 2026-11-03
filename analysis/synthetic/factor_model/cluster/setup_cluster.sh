#!/bin/bash
# ============================================================
# One-time setup on the cluster (pattern from SD/cluster/setup_cluster.sh).
# Run interactively after cloning/syncing the repo:
#   cd ~/OrderStats
#   bash analysis/synthetic/factor_model/cluster/setup_cluster.sh
# ============================================================
set -e

echo "=== 1. Check Julia ==="
if ! command -v julia &> /dev/null; then
    echo "Julia not found. Install it first:"
    echo "  curl -fsSL https://install.julialang.org | sh"
    exit 1
fi
julia --version

echo ""
echo "=== 2. Instantiate Julia project ==="
julia --project=. -e 'import Pkg; Pkg.instantiate(); Pkg.precompile()'

echo ""
echo "=== 3. Create directories ==="
mkdir -p analysis/synthetic/factor_model/cluster/logs
mkdir -p output/synthetic/factor_model/results_b

echo ""
echo "=== 4. Smoke test one cell (small budget) ==="
cd analysis/synthetic/factor_model/cluster
julia --project=../../../.. run_task_b.jl 1 8000   # one cell, as a smoke test
rm -f output/synthetic/factor_model/results_b/CMP_starnnf_sqrt_999.csv
echo ""
echo "Setup complete. Submit with: sbatch submit_array_b.sbatch"
