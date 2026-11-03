# Section 6.2 parameter recovery, negative binomial order statistics.
#
#   julia --project=. analysis/synthetic/run_recovery_negbin.jl [outdir]
#
# Ported from revison_experiments/parameter_recovery_nb.ipynb (grid cell) the same way as
# the Poisson driver. Two differences from that notebook are deliberate:
#
#  * D IS FIXED AT 5. The published figure was drawn from the D = 5 samples
#    (NBSampletype<t>D5<p>.jld) while the draft's text said "fixed D = 3"; the text was
#    the odd one out and was corrected to 5 on 3 Nov 2026. The D-inferring variant is
#    parked, not reported.
#  * alpha is the quantity the sampler calls "mu". The draft's mu = 50 is the MEAN, and
#    alpha is chosen to hit it: alpha = mu * p / (1 - p), so that alpha (1 - p) / p = 50.
#    Both are reported below so neither gets read for the other.
#
# DESIGN (draft Section 6.2). For each p in {0.25, 0.5, 0.75} and each of Min / Med / Max,
# draw N = 500 training and 250 test points from OrderStatistic(NegativeBinomial(alpha, p),
# D = 3, j), then fit the matching model with D fixed and alpha, p free. Priors
# alpha ~ Gamma(1, 0.01), p ~ Beta(1, 1); p is drawn on a grid (griddy = true), which is
# what the draft's "initialization procedure ... due to slow convergence" refers to.
# Eight chains, 500 retained samples each after 5000 warmup, no thinning.
#
# Writes one .jld per (type, p) holding the raw per-chain samples, plus results.jld holding
# the 9 summary statistics per cell.

using Distributions, JLD, Random

const ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(ROOT, "revison_experiments", "mcmc_stuff.jl"))
include(joinpath(ROOT, "models", "other_models", "OrderStatisticNegBinUnivariate1.jl"))

const OUT = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "output", "synthetic", "recovery_negbin")

# data-generating parameters
const MU     = 50                 # the MEAN, not alpha
const PLIST  = [0.25, 0.5, 0.75]
const N      = 500
const NTEST  = 250
const D      = 5                  # fixed; see header
const TYPES  = [1, 2, 3]          # 1 = Min, 2 = Med, 3 = Max
# MCMC
const NSAMPLES = 500
const NBURNIN  = 5000
const NTHIN    = 1
const NCHAINS  = 8
# model/prior
const A, B   = 1.0, 0.01          # alpha ~ Gamma(a, b)
const ALPHA0 = 1.0                # p ~ Beta(alpha0, beta0)
const BETA0  = 1.0

# ESS/Rhat are computed on the two IDENTIFIED functionals -- the mean alpha(1-p)/p and
# 1/p -- rather than on alpha and p separately, which trade off against each other.
function fitcell(model, modeltest, data, datatest, nchains)
    r = rand(1:10_000)
    samples_lst = []
    time = @elapsed for c in 1:nchains
        push!(samples_lst, fit(model, data; nsamples=NSAMPLES, nburnin=NBURNIN, nthin=NTHIN,
                               mask=nothing, initseed=r * c, verbose=false, griddy=true))
    end
    chain_mat = zeros(length(samples_lst[1]), 2, nchains)
    for i in 1:length(samples_lst), j in 1:length(samples_lst[i])
        s = samples_lst[i][j]
        chain_mat[j, 1, i] = s["mu"] * (1 - s["p"]) / s["p"]
        chain_mat[j, 2, i] = 1 / s["p"]
    end
    st = vcat(samples_lst...)
    inforate = evaluateInfoRate(modeltest, datatest, st;
                                mask=Bool.(ones(modeltest.N)), verbose=false)
    avgalpha = sum(s["mu"] for s in st) / length(st)
    avgp     = sum(s["p"]  for s in st) / length(st)
    avgmean  = sum(s["mu"] * (1 - s["p"]) / s["p"] for s in st) / length(st)
    ess  = ess_multichain(chain_mat)
    rh   = rhat_split_multivariate(chain_mat)
    return [inforate, avgalpha, avgp, avgmean, time, ess[1], ess[2], rh[1], rh[2]], samples_lst
end

function main()
    mkpath(OUT)
    Random.seed!(20260205)        # the notebook did not seed; pinned so the grid is repeatable
    results = zeros(length(TYPES), length(PLIST), 9)
    for (t, type) in enumerate(TYPES), (pi_, p) in enumerate(PLIST)
        j     = type == 1 ? 1 : type == 2 ? div(D, 2) + 1 : D
        alpha = MU * p / (1 - p)
        Y_N     = rand(OrderStatistic(NegativeBinomial(alpha, p), D, j), N)
        Y_Ntest = rand(OrderStatistic(NegativeBinomial(alpha, p), D, j), NTEST)
        data     = Dict("Y_NM" => Y_N)
        datatest = Dict("Y_NM" => Y_Ntest)
        model     = OrderStatisticNegBinUnivariate(N,     1, A, B, ALPHA0, BETA0, D, j)
        modeltest = OrderStatisticNegBinUnivariate(NTEST, 1, A, B, ALPHA0, BETA0, D, j)
        stats, samples = fitcell(model, modeltest, data, datatest, NCHAINS)
        results[t, pi_, :] = stats
        save(joinpath(OUT, "NBSampletype$(type)D$(D)p$(p).jld"), "samples", samples)
        println("p = $p  type = $type  avg mean = $(round(stats[4], digits=2))  avg p = $(round(stats[3], digits=3))")
    end
    save(joinpath(OUT, "results.jld"), "results", results, "plist", PLIST, "types", TYPES, "D", D)
    println("\n-> $(joinpath(OUT, "results.jld"))")
end

main()
