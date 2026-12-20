# Library: one cell of the Section 6.3 production run (see run_task_b.jl): fit (dataset, model, seed),
# evaluate, and write a single CSV row. Designed for cluster array jobs or
# local parallel driving; cells are independent.
#
# Driven by run_task_b.jl, one array task at a time; cells are independent.
#   dataset: CMP | GC | Poisson | NB
#   model:   poisson | medpois | nb | mednb | star_id | star_sqrt
#            | starnnf_id | starnnf_sqrt
#   seed:    mask/replicate seed (1..25)
# Defaults: nsamples=1000 nburnin=5000 nthin=5 nchains=4  (2x the paper's
#   retained samples, so every model clears ESS >= 1000 on evaluated
#   functionals with margin)
#
# Output row (results/<dataset>_<model>_<seed>.csv):
#   dataset,model,seed,inforate,essmu_bulk_med,essmu_bulk_min,essmu_tail_med,
#   essmu_tail_min,rhatmu_rank_med,rhatmu_rank_max,essll_bulk,essll_tail,rhatll_rank,
#   time_s,iters_per_chain

include("../../../../models/factormodels/STARMFNN.jl")
include("../../../../models/factormodels/STARMFG.jl")
include("../../../../models/factormodels/OrderStatisticPoissonMF.jl")
include("../../../../models/factormodels/OrderStatisticNegBinMF.jl")
include("../../../../models/factormodels/PoissonMF.jl")
include("../../../../models/factormodels/NegBinMF.jl")
include("../../../../revison_experiments/mcmc_stuff.jl")
using JLD
using CSV, DataFrames
using Combinatorics
using Random
using Statistics
# QUALIFIED, not `using`: mcmc_stuff.jl (included above) defines its own
# ess(::AbstractVector; maxlag), so a bare `using` leaves that definition
# winning in Main and every ess(A; kind=...) call below fails with a
# MethodError. Julia warns about the clash at include time but the failure
# only surfaces at the first cell.
import MCMCDiagnosticTools as MCD
# Sweep output lives under output/, with every other run output -- not beside this
# script. SWEEPDIR overrides.
const SWEEP = get(ENV, "SWEEPDIR",
    abspath(joinpath(@__DIR__, "..", "..", "..", "..", "output", "synthetic", "factor_model")))

using Printf

const K = 3

function run_one(dataset::String, mname::String, seed::Int;
                 NSAMPLES::Int=5000, NBURNIN::Int=5000, NTHIN::Int=1, NCHAINS::Int=4,
                 design::String="A")

    # DESIGN A (submitted experiment): one fixed matrix per DGP; `seed` varies
    # only the heldout mask and the chain inits, so replicates are train/test
    # splits of a single dataset.
    #
    # DESIGN B: a freshly drawn dataset per seed (gen/make_datasets.R, NOT shipped), so
    # replicates vary the dataset AND its mask, and the reported SE is a
    # sampling SE over datasets. B writes to results_b/ -- never results/ --
    # because run_task skips on the existence of results/<ds>_<model>_<seed>.csv
    # and the two designs share that filename, so a shared directory would merge
    # the two experiments silently.
    #
    # DESIGN C (revision 2): design B with the staircase support geometry from
    # revision2_experiments/oblique_factors/cluster/make_datasets_stair.R.
    # Separate data and results roots so it can never merge with B.
    @assert design in ("A", "B", "C") "design must be \"A\", \"B\" or \"C\", got $design"

    if design == "A"
        # Design A data does not ship -- this branch is here for an archive that has it.
        datadir = joinpath(@__DIR__, "../../../../revison_experiments/factorexperiment/data")
        datafiles = Dict("CMP" => "CMPfactor.csv", "GC" => "GCfactor.csv",
                         "Poisson" => "Poisfactor.csv", "NB" => "NBfactor.csv")
        resroot = "results"
    elseif design == "B"
        datadir = joinpath(SWEEP, "gen_data")
        datafiles = Dict(d => "$(d)_Y_$(seed).csv" for d in ("CMP", "GC", "Poisson", "NB"))
        resroot = "results_b"
    else
        datadir = get(ENV, "STAIRDATA", joinpath(SWEEP, "stair_data"))
        datafiles = Dict(d => "$(d)_Y_$(seed).csv" for d in ("CMP", "GC", "Poisson", "NB"))
        resroot = "results_stair"
    end

    mat = Matrix(CSV.read(joinpath(datadir, datafiles[dataset]), DataFrame))[1:end, 2:end]
    N, M = size(mat)
    data = Dict("Y_NM" => mat)

    # model registry: (constructor, fit kwargs, mean functional)
    uv(st) = vec(st["U_NK"] * st["V_KM"])
    uvp(st) = vec(st["U_NK"] * st["V_KM"]) .* (1 - st["p"]) ./ st["p"]  # NB identified mean
    registry = Dict(
        "poisson"      => (() -> PoissonMF(N, M, K, 1.0, 1.0, 1.0, 0.01), Dict(), uv),
        # Dmax = 9, matching the OddBinomial(9,.5) prior stated in Section 6.3. Was 15:
        # the posterior never approached that boundary (largest inferred D = 5, on GC),
        # paired heldout IR differences between Dmax 9 and 15 covered zero on all four
        # DGPs across 8 seeds, and 9 is ~1.3x faster because the D-update scores 5
        # candidates rather than 8.
        "medpois"      => (() -> OrderStatisticPoissonMF(N, M, K, 1.0, 1.0, 1.0, 0.01, 9, 2, 0.5),
                           Dict(), uv),
        "nb"           => (() -> NegBinMF(N, M, K, 1.0, 1.0, 1.0, 0.01, 1.0, 1.0), Dict(), uvp),
        "mednb"        => (() -> OrderStatisticNegBinMF(N, M, K, 1.0, 1.0, 1.0, 0.01, 1.0, 1.0, 3, 2),
                           Dict(), uvp),
        "star_id"      => (() -> STARMFG(N, M, K, 1.0, 1.0, identity, identity), Dict(), uv),
        "star_sqrt"    => (() -> STARMFG(N, M, K, 1.0, 1.0, sqrt, x -> x^2), Dict(), uv),
        "starnnf_id"   => (() -> STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity), Dict(), uv),
        "starnnf_sqrt" => (() -> STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, sqrt, x -> x^2), Dict(), uv),
    )
    makemodel, opts, meanfun = registry[mname]

    Random.seed!(seed)
    mask = rand(N, M) .< 0.2
    heldout = [(i, j) for i in 1:N for j in 1:M if mask[i, j]]

    model = makemodel()
    samples_lst = []
    t = @elapsed for ch in 1:NCHAINS
        s = fit(model, copy(data); nsamples=NSAMPLES, nburnin=NBURNIN, nthin=NTHIN,
                mask=mask, initseed=seed * 1000 + ch, verbose=false, opts...)
        push!(samples_lst, s)
    end

    chain_mu = zeros(NSAMPLES, N * M, NCHAINS)
    chain_ll = zeros(NSAMPLES, 1, NCHAINS)
    for ch in 1:NCHAINS, s in 1:NSAMPLES
        st = samples_lst[ch][s]
        chain_mu[s, :, ch] = meanfun(st)
        chain_ll[s, 1, ch] = mean(evalulateLogLikelihood(model, st, data, nothing, i, j)
                                  for (i, j) in heldout)
    end
    # Diagnostics, on the standard estimators. This used to be a second pass
    # (recompute_diag.jl) over the saved samples, because the sweep originally reported
    # ess_multichain from revison_experiments/mcmc_stuff.jl, which CONCATENATES the four
    # chains end to end and so cannot see between-chain disagreement. Computing it here
    # costs nothing -- the chains are already in memory -- and removes the possibility of
    # the two passes disagreeing about what they measured.
    #
    # MCMCDiagnosticTools wants (draws, chains, params); chain_mu is (draws, params,
    # chains), hence the permute.
    A = permutedims(chain_mu, (1, 3, 2))
    L = permutedims(chain_ll, (1, 3, 2))
    essmu_bulk = [MCD.ess(A[:, :, p:p]; kind = :bulk) for p in 1:size(A, 3)]
    essmu_tail = [MCD.ess(A[:, :, p:p]; kind = :tail) for p in 1:size(A, 3)]
    rhmu_rank  = [MCD.rhat(A[:, :, p:p]; kind = :rank) for p in 1:size(A, 3)]
    # A per-slice call returns a 1-ELEMENT VECTOR, not a scalar, so the
    # comprehensions above build a Vector{Vector{Float64}}; filtering that with
    # isfinite throws. Flatten before filtering. Likewise L has one parameter,
    # so its diagnostics come back as 1-vectors that the %.1f formats below
    # cannot take -- unwrap them with only().
    fin(v) = (w = filter(isfinite, reduce(vcat, v; init = Float64[]));
              isempty(w) ? [NaN] : w)
    essmu_bulk, essmu_tail, rhmu_rank = fin(essmu_bulk), fin(essmu_tail), fin(rhmu_rank)
    scalarize(x) = x isa AbstractArray ? (isempty(x) ? NaN : only(x)) : x
    essll_bulk = scalarize(MCD.ess(L; kind = :bulk))
    essll_tail = scalarize(MCD.ess(L; kind = :tail))
    rhll_rank  = scalarize(MCD.rhat(L; kind = :rank))
    ir = evaluateInfoRate(model, data, vcat(samples_lst...), mask=mask, verbose=false)

    # save posterior samples (Float32, chain-major: global index (ch-1)*NSAMPLES+s)
    # so metrics can be recomputed later without refitting. ~2-4 MB/cell.
    # SAVESAMPLES=0 skips the ~2-4 MB/cell posterior dump. Default 1, so designs
    # A and B behave exactly as before; design C uses it to keep only the arms
    # whose factor recovery is actually scored.
    if get(ENV, "SAVESAMPLES", "1") == "1"
    sampdir = joinpath(SWEEP, resroot, "samples")
    mkpath(sampdir)
    U_save = zeros(Float32, NCHAINS * NSAMPLES, N, K)
    V_save = zeros(Float32, NCHAINS * NSAMPLES, K, M)
    scalars = Dict{String,Vector{Float64}}()
    for key in ["sigma2", "p", "D"]
        if haskey(samples_lst[1][1], key)
            scalars[key] = [samples_lst[ch][s][key] for ch in 1:NCHAINS for s in 1:NSAMPLES]
        end
    end
    for ch in 1:NCHAINS, s in 1:NSAMPLES
        U_save[(ch-1)*NSAMPLES+s, :, :] = samples_lst[ch][s]["U_NK"]
        V_save[(ch-1)*NSAMPLES+s, :, :] = samples_lst[ch][s]["V_KM"]
    end
    sampdict = Dict{String,Any}("U" => U_save, "V" => V_save,
                                "llik_chain" => chain_ll, "mask" => collect(mask),
                                "nchains" => NCHAINS, "nsamples" => NSAMPLES,
                                "nthreads" => Threads.nthreads())
    for (k, v) in scalars
        sampdict["scalar_" * k] = v
    end
    JLD.save(joinpath(sampdir, "$(dataset)_$(mname)_$(seed)_samples.jld"), sampdict, compress=true)
    end

    outdir = joinpath(SWEEP, resroot)
    mkpath(outdir)
    open(joinpath(outdir, "$(dataset)_$(mname)_$(seed).csv"), "w") do io
        println(io, "dataset,model,seed,inforate,essmu_bulk_med,essmu_bulk_min," *
                    "essmu_tail_med,essmu_tail_min,rhatmu_rank_med,rhatmu_rank_max," *
                    "essll_bulk,essll_tail,rhatll_rank,time_s,iters_per_chain")
        @printf(io, "%s,%s,%d,%.6f,%.1f,%.1f,%.1f,%.1f,%.4f,%.4f,%.1f,%.1f,%.4f,%.1f,%d\n",
                dataset, mname, seed, ir,
                median(essmu_bulk), minimum(essmu_bulk),
                median(essmu_tail), minimum(essmu_tail),
                median(rhmu_rank), maximum(rhmu_rank),
                essll_bulk, essll_tail, rhll_rank, t,
                NBURNIN + NTHIN * NSAMPLES)
    end
    @printf("done %s %s seed %d: ir %.4f essmu %.0f essll %.0f (%.0fs)\n",
            dataset, mname, seed, ir, median(essmu_bulk), essll_bulk, t)
    return ir

end
