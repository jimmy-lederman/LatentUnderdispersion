# One array task of the Section 6.3 sweep. Writes to results_stair/, which
# summary/pack_results.py packs into results_stair.csv.
#   julia --project=../../../.. run_task.jl <task_id> <njobs>

include("cell_lib.jl")

using Random

task_id = parse(Int, ARGS[1])
njobs = parse(Int, ARGS[2])
const TOTAL = 8000
const NSEEDS_T = 250
DATASETS = ["CMP", "GC", "Poisson", "NB"]
MODELS = ["poisson", "medpois", "nb", "mednb", "star_id", "star_sqrt",
          "starnnf_id", "starnnf_sqrt"]

# Shuffle so MODEL is decorrelated from position
# in the task, and node-load drift does not bias the timing column.
const ORDER = shuffle(MersenneTwister(20260913), collect(1:TOTAL))

for cell in ORDER[task_id:njobs:TOTAL]
    idx = cell - 1
    seed = idx % NSEEDS_T + 1
    m = MODELS[(idx ÷ NSEEDS_T) % 8 + 1]
    ds = DATASETS[idx ÷ (NSEEDS_T * 8) + 1]
    out = joinpath(SWEEP, "results_stair", "$(ds)_$(m)_$(seed).csv")
    if isfile(out) && filesize(out) > 0
        println("skip $ds $m $seed (done)")
        continue
    end
    println("--- cell $cell/$TOTAL: $ds $m seed $seed")
    flush(stdout)
    try
        run_one(ds, m, seed)
    catch e
        msg = sprint(showerror, e)
        println("FAILED: $ds $m $seed: ", first(msg, 300))
    end
    flush(stdout)
end
println("task $task_id complete")
