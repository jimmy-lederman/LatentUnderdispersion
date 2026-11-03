# One array task of the DESIGN B run: a freshly drawn dataset per seed
# (gen/make_datasets.R) rather than one fixed matrix per DGP. Loads
# packages/models ONCE, then runs all of this task's cells in-process
# (round-robin: cells task_id, task_id + njobs, ...). Skips completed cells;
# a cell failure is logged and does not kill the task.
#
# Writes to results_b/ (run_one's design="B" branch), NEVER results/: the two
# designs share the <dataset>_<model>_<seed>.csv naming, so a shared directory
# would merge them invisibly.
#
# Usage: julia --project=../../../.. run_task_b.jl <task_id> <njobs>

include("cell_lib.jl")

using Random

task_id = parse(Int, ARGS[1])
njobs = parse(Int, ARGS[2])
const TOTAL = 8000
const NSEEDS_T = 250
DATASETS = ["CMP", "GC", "Poisson", "NB"]
MODELS = ["poisson", "medpois", "nb", "mednb", "star_id", "star_sqrt",
          "starnnf_id", "starnnf_sqrt"]

# Same rationale as run_task.jl: shuffle so MODEL is decorrelated from position
# in the task, and node-load drift does not bias the timing column. Distinct
# stream from design A so the two campaigns do not run in lockstep.
const ORDER = shuffle(MersenneTwister(20260913), collect(1:TOTAL))

for cell in ORDER[task_id:njobs:TOTAL]
    idx = cell - 1
    seed = idx % NSEEDS_T + 1
    m = MODELS[(idx ÷ NSEEDS_T) % 8 + 1]
    ds = DATASETS[idx ÷ (NSEEDS_T * 8) + 1]
    out = joinpath(@__DIR__, "results_b", "$(ds)_$(m)_$(seed).csv")
    if isfile(out) && filesize(out) > 0
        println("skip $ds $m $seed (done)")
        continue
    end
    println("--- cell $cell/$TOTAL: $ds $m seed $seed [design B]")
    flush(stdout)
    try
        run_one(ds, m, seed; design="B")
    catch e
        msg = sprint(showerror, e)
        println("FAILED: $ds $m $seed: ", first(msg, 300))
    end
    flush(stdout)
end
println("task $task_id complete")
