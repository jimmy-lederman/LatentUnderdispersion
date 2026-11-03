# Full diagnostic sweep: all eight models (Poisson, MedPois, NB, MedNB,
# Gaussian STAR id/sqrt, STAR-NN id/sqrt) on the CURRENT four Section 6.3
# datasets, seeds 1:5, exactly matching the original factor-experiment
# configuration (models/priors/inits from
# revison_experiments/factorexperiment/revisonfactor.ipynb cell 3).
#
# Purposes:
#  1. Settle the GC provenance question: baselines refit on today's
#     GCfactor.csv either reproduce Table 1's GC column (~ -1.14/-1.01) or
#     results_thin's (~ -1.65/-1.59).
#  2. Thorough diagnostics on IDENTIFIED functionals for every model:
#       - fitted means mu_ij: median & min ESS, median & max split R-hat
#       - scalar heldout mean-log-likelihood chain: ESS & R-hat
#       - wall-clock: seconds per 100 iterations per chain, and ESS per second
#
# Usage: julia --project=. revision2_experiments/star_nonneg/full_diagnostics.jl
# (write output to a log; do not pipe through tail)

include("../../../models/STARmodels/revision2/STARMFNN.jl")
include("../../../models/STARmodels/STARMF.jl")
include("../../../models/other_models/OrderStatisticPoissonMFprior.jl")
include("../../../models/other_models/OrderStatisticNegBinMF.jl")
include("../../../models/other_models/PoissonMF.jl")
include("../../../models/other_models/NegBinMF.jl")
include("../../../revison_experiments/mcmc_stuff.jl")
using CSV, DataFrames
using JLD
using Random
using Statistics
using Printf

const NSAMPLES = 500
const NBURNIN = 5000
const NTHIN = 5
const NCHAINS = 4
const K = 3
const SEEDS = 1:5

# parameters exactly as in revisonfactor.ipynb cell 3
const a = 1.0; const b = 1.0; const c = 1.0; const d = 0.01
const alpha0 = 1.0; const beta0 = 1.0
const Dmax = 15; const p0 = 0.5

datadir = joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/data")
datasets = [("CMP", "CMPfactor.csv"), ("GC", "GCfactor.csv"),
            ("Poisson", "Poisfactor.csv"), ("NB", "NBfactor.csv")]

function makemodels(N, M)
    [
        ("Poisson",      () -> PoissonMF(N, M, K, a, b, c, d),                          Dict()),
        ("MedPois",      () -> OrderStatisticPoissonMF(N, M, K, a, b, c, d, Dmax, 2, p0),
                         Dict(:constantinit => Dict("D" => 1), :skipupdate => ["D"])),
        ("NB",           () -> NegBinMF(N, M, K, a, b, c, d, alpha0, beta0),            Dict(:griddy => true)),
        ("MedNB",        () -> OrderStatisticNegBinMF(N, M, K, a, b, c, d, alpha0, beta0, 3, 2),
                         Dict(:griddy => true)),
        ("STAR id",      () -> STARMF(N, M, K, 1.0, 1.0, identity, identity),           Dict()),
        ("STAR sqrt",    () -> STARMF(N, M, K, 1.0, 1.0, sqrt, x -> x^2),               Dict()),
        ("STAR-NN id",   () -> STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity), Dict()),
        ("STAR-NN sqrt", () -> STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, sqrt, x -> x^2),     Dict()),
    ]
end

# results[dataset, seed, model, metric]:
# 1 inforate, 2 medESS(mu), 3 minESS(mu), 4 medRhat(mu), 5 maxRhat(mu),
# 6 ESS(llik), 7 Rhat(llik), 8 time(s, all chains), 9 ESS(mu med)/s
results = fill(NaN, length(datasets), length(SEEDS), 8, 9)

for (di, (dname, fname)) in enumerate(datasets)
    mat = Matrix(CSV.read(joinpath(datadir, fname), DataFrame))[1:end, 2:end]
    N, M = size(mat)
    data = Dict("Y_NM" => mat)  # keep Int: Multinomial augmentation requires integer counts
    models = makemodels(N, M)
    for (si, seed) in enumerate(SEEDS)
        Random.seed!(seed)
        mask = rand(N, M) .< 0.2
        heldout = [(i, j) for i in 1:N, j in 1:M if mask[i, j]]
        for (mi, (mname, makemodel, opts)) in enumerate(models)
            model = makemodel()
            samples_lst = []
            t = @elapsed for ch in 1:NCHAINS
                s = fit(model, copy(data); nsamples=NSAMPLES, nburnin=NBURNIN,
                        nthin=NTHIN, mask=mask, initseed=seed * 1000 + ch,
                        verbose=false, opts...)
                push!(samples_lst, s)
            end

            # identified functionals: fitted means mu_ij
            chain_mu = zeros(NSAMPLES, N * M, NCHAINS)
            # scalar chain: mean heldout log-likelihood per posterior sample
            chain_ll = zeros(NSAMPLES, 1, NCHAINS)
            for ch in 1:NCHAINS, s in 1:NSAMPLES
                st = samples_lst[ch][s]
                chain_mu[s, :, ch] = vec(st["U_NK"] * st["V_KM"])
                chain_ll[s, 1, ch] = mean(evalulateLogLikelihood(model, st, data, nothing, i, j)
                                          for (i, j) in heldout)
            end
            essmu = ess_multichain(chain_mu)
            rhmu = rhat_split_multivariate(chain_mu)
            essll = ess_multichain(chain_ll)[1]
            rhll = rhat_split_multivariate(chain_ll)[1]
            ir = evaluateInfoRate(model, data, vcat(samples_lst...), mask=mask, verbose=false)

            results[di, si, mi, :] = [ir, median(essmu), minimum(essmu), median(rhmu),
                                      maximum(rhmu), essll, rhll, t, median(essmu) / t]
            @printf("%-8s seed %d %-13s ir %8.4f | ESSmu med %6.0f min %5.0f | Rhat med %.3f max %.3f | ESSll %6.0f Rhatll %.3f | %5.1fs | ESS/s %6.1f\n",
                    dname, seed, mname, ir, median(essmu), minimum(essmu),
                    median(rhmu), maximum(rhmu), essll, rhll, t, median(essmu) / t)
            flush(stdout)
        end
    end
end

JLD.save(joinpath(@__DIR__, "full_diagnostics_results.jld"), "results", results)

modelnames = [m[1] for m in makemodels(2, 2)]
println("\n===== inforate (mean +/- 1.96*sd/sqrt(5)) on CURRENT data =====")
@printf("%-14s", "model")
for (dn, _) in datasets @printf(" %17s", dn) end; println()
for mi in 1:8
    @printf("%-14s", modelnames[mi])
    for di in 1:4
        v = results[di, :, mi, 1]
        @printf("   %7.2f +/- %.2f", mean(v), 1.96 * std(v) / sqrt(length(v)))
    end
    println()
end

println("\n===== diagnostics (mean over seeds): medESS(mu) | minESS | maxRhat(mu) | ESS(llik) | Rhat(llik) | ESS/s =====")
for di in 1:4
    println("--- ", datasets[di][1])
    for mi in 1:8
        @printf("%-14s med %6.0f | min %5.0f | maxR %.3f | ESSll %6.0f | Rll %.3f | ESS/s %6.1f\n",
                modelnames[mi], mean(results[di, :, mi, 2]), mean(results[di, :, mi, 3]),
                mean(results[di, :, mi, 5]), mean(results[di, :, mi, 6]),
                mean(results[di, :, mi, 7]), mean(results[di, :, mi, 9]))
    end
end
