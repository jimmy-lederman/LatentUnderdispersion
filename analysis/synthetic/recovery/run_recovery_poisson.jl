# Section 6.2 parameter recovery, Poisson order statistics.
#
#   julia --project=. analysis/synthetic/run_recovery_poisson.jl [outdir]
#
# Ported from revison_experiments/parameter_recovery.ipynb, which is the only place this
# experiment ever existed. The notebook is not tracked and depended on an absolute path on
# the author's machine; nothing else about the design is changed here, so re-running this
# reproduces the grid behind Figure fig:recoverpoisson and the (currently commented-out)
# table:poisrecover.
#
# DESIGN (draft Section 6.2). For each D in {1, 5, 9} and each of Min / Med / Max, draw
# N = 500 training and 250 test points from OrderStatistic(Poisson(mu = 50), D, j), where
# j = 1 (Min), (D div 2) + 1 (Med), or D (Max), then fit the matching model with D and the
# shifted-/odd-binomial order prior both free. Dmax = 15, mu ~ Gamma(1, 0.01),
# q ~ Beta(1, 1). Eight chains, 500 retained samples each after 5000 warmup, no thinning.
#
# D IS INITIALIZED AT 1 (constantinit). That is deliberate and is what the draft's MinPois
# discussion is about: the Min model cannot climb away from D = 1 because D moves the mean
# and the dispersion together. Do not "fix" it without rewriting that paragraph.
#
# Writes one .jld per (type, D) holding the raw per-chain samples, plus results.jld holding
# the 6 summary statistics per cell. summarize_recovery.jl turns those into the numbers the
# draft quotes. The figure itself is assembled by hand from panel PDFs -- see
# summary/synthetic/recovery/summarize_recovery.jl.

using Distributions, JLD, Random

const ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(ROOT, "revison_experiments", "mcmc_stuff.jl"))
include(joinpath(ROOT, "models", "univariate", "OrderStatisticPoissonUnivariate.jl"))

const OUT = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "output", "synthetic", "recovery_poisson")

# data-generating parameters
const MU     = 50
const N      = 500
const NTEST  = 250
const DLIST  = [1, 5, 9]
const TYPES  = [1, 2, 3]          # 1 = Min, 2 = Med, 3 = Max
# MCMC
const NSAMPLES = 500
const NBURNIN  = 5000
const NTHIN    = 1
const NCHAINS  = 8
# model/prior
const A, B     = 1.0, 0.01        # mu ~ Gamma(a, b)
const DMAX     = 15
const ALPHA0   = 1.0              # q ~ Beta(alpha0, beta0)
const BETA0    = 1.0

# Same helper the notebook used. ESS/Rhat are computed on mu only: D is discrete and
# frequently pinned, so a continuous-chain diagnostic on it is not meaningful.
function fitcell(model, modeltest, data, datatest, nchains; constantinit=nothing)
    r = rand(1:10_000)
    samples_lst = []
    time = @elapsed for c in 1:nchains
        push!(samples_lst, fit(model, data; nsamples=NSAMPLES, nburnin=NBURNIN, nthin=NTHIN,
                               mask=nothing, initseed=r * c, verbose=false,
                               constantinit=constantinit))
    end
    chain_mat = zeros(length(samples_lst[1]), 1, nchains)
    for i in 1:length(samples_lst), j in 1:length(samples_lst[i])
        chain_mat[j, 1, i] = samples_lst[i][j]["mu"]
    end
    samples_test = vcat(samples_lst...)
    inforate = evaluateInfoRate(modeltest, datatest, samples_test;
                                mask=Bool.(ones(modeltest.N)), verbose=false)
    avgmu = sum(s["mu"] for s in samples_test) / length(samples_test)
    avgD  = sum(s["D"]  for s in samples_test) / length(samples_test)
    return [inforate, avgmu, avgD, time,
            ess_multichain(chain_mat)[1], rhat_split_univariate(chain_mat)], samples_lst
end

function main()
    mkpath(OUT)
    Random.seed!(20260216)        # the notebook did not seed; pinned so the grid is repeatable
    results = zeros(length(DLIST), length(TYPES), 6)
    for (d, D) in enumerate(DLIST), type in TYPES
        j = type == 1 ? 1 : type == 2 ? div(D, 2) + 1 : D
        Y_N     = rand(OrderStatistic(Poisson(MU), D, j), N)
        Y_Ntest = rand(OrderStatistic(Poisson(MU), D, j), NTEST)
        data     = Dict("Y_NM" => Y_N)
        datatest = Dict("Y_NM" => Y_Ntest)
        model     = OrderStatisticPoissonUnivariate(N,     1, A, B, DMAX, type, ALPHA0, BETA0)
        modeltest = OrderStatisticPoissonUnivariate(NTEST, 1, A, B, DMAX, type, ALPHA0, BETA0)
        stats, samples = fitcell(model, modeltest, data, datatest, NCHAINS;
                                 constantinit=Dict("D" => 1))
        results[d, type, :] = stats
        save(joinpath(OUT, "PoissonSampletype$(type)D$(D).jld"), "samples", samples)
        println("D = $D  type = $type  avg mu = $(round(stats[2], digits=2))  avg D = $(round(stats[3], digits=2))")
    end
    save(joinpath(OUT, "results.jld"), "results", results, "Dlist", DLIST, "types", TYPES)
    println("\n-> $(joinpath(OUT, "results.jld"))")
end

main()
