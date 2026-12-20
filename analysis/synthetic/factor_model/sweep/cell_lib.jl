# One cell of the Section 6.3 sweep: fit (dataset, model, seed), evaluate, write a CSV row.
#   dataset: CMP | GC | Poisson | NB
#   model:   poisson | medpois | nb | mednb | star_id | star_sqrt | starnnf_id | starnnf_sqrt

include("../../../../models/factormodels/STARMFNN.jl")
include("../../../../models/factormodels/STARMFG.jl")
include("../../../../models/factormodels/OrderStatisticPoissonMF.jl")
include("../../../../models/factormodels/OrderStatisticNegBinMF.jl")
include("../../../../models/factormodels/PoissonMF.jl")
include("../../../../models/factormodels/NegBinMF.jl")
include("../../../../helper/mcmc_stuff.jl")
using JLD
using CSV, DataFrames
using Combinatorics
using Random
using Statistics
import MCMCDiagnosticTools as MCD
# Sweep output lives under output/, with every other run output, not beside this
# script. SWEEPDIR overrides.
const SWEEP = get(ENV, "SWEEPDIR",
    abspath(joinpath(@__DIR__, "..", "..", "..", "..", "output", "synthetic", "factor_model")))

using Printf

const K = 3

function run_one(dataset::String, mname::String, seed::Int;
                 NSAMPLES::Int=5000, NBURNIN::Int=5000, NTHIN::Int=1, NCHAINS::Int=4)

    datadir = get(ENV, "STAIRDATA", joinpath(SWEEP, "stair_data"))
    datafiles = Dict(d => "$(d)_Y_$(seed).csv" for d in ("CMP", "GC", "Poisson", "NB"))
    resroot = "results_stair"

    mat = Matrix(CSV.read(joinpath(datadir, datafiles[dataset]), DataFrame))[1:end, 2:end]
    N, M = size(mat)
    data = Dict("Y_NM" => mat)

    # model registry: (constructor, fit kwargs, mean functional)
    uv(st) = vec(st["U_NK"] * st["V_KM"])
    uvp(st) = vec(st["U_NK"] * st["V_KM"]) .* (1 - st["p"]) ./ st["p"]  # NB identified mean
    registry = Dict(
        "poisson"      => (() -> PoissonMF(N, M, K, 1.0, 1.0, 1.0, 0.01), Dict(), uv),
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
    A = permutedims(chain_mu, (1, 3, 2))
    L = permutedims(chain_ll, (1, 3, 2))
    essmu_bulk = [MCD.ess(A[:, :, p:p]; kind = :bulk) for p in 1:size(A, 3)]
    essmu_tail = [MCD.ess(A[:, :, p:p]; kind = :tail) for p in 1:size(A, 3)]
    rhmu_rank  = [MCD.rhat(A[:, :, p:p]; kind = :rank) for p in 1:size(A, 3)]
    fin(v) = (w = filter(isfinite, reduce(vcat, v; init = Float64[]));
              isempty(w) ? [NaN] : w)
    essmu_bulk, essmu_tail, rhmu_rank = fin(essmu_bulk), fin(essmu_tail), fin(rhmu_rank)
    scalarize(x) = x isa AbstractArray ? (isempty(x) ? NaN : only(x)) : x
    essll_bulk = scalarize(MCD.ess(L; kind = :bulk))
    essll_tail = scalarize(MCD.ess(L; kind = :tail))
    rhll_rank  = scalarize(MCD.rhat(L; kind = :rank))
    ir = evaluateInfoRate(model, data, vcat(samples_lst...), mask=mask, verbose=false)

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
