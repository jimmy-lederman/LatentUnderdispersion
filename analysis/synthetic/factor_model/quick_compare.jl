# Quick comparison: STAR-NN (g = identity, sqrt) on all four Section 6.3
# data-generating processes (CMP, GC, Poisson, NB), seeds 1:5, with the SAME
# mask construction and MCMC settings as the original factor experiment
# (revison_experiments/factorexperiment/revisonfactor.ipynb). Results are
# therefore directly comparable to the stored 5-seed run results_thin.jld
# (the source of the published Table 1 / Table D.1 numbers), which is loaded
# and printed alongside.
#
# Reports heldout info rate (mean +/- 1.96*sd/sqrt(nseeds)), median ESS and
# split R-hat of the fitted means mu_ij, and per-chain time per 100
# iterations. Saves raw results to quick_compare_results.jld.
#
# Usage: julia --project=. revision2_experiments/star_nonneg/quick_compare.jl

include("../../../models/STARmodels/revision2/STARMFNN.jl")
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

datadir = joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/data")
datasets = [("CMP", "CMPfactor.csv"), ("GC", "GCfactor.csv"),
            ("Poisson", "Poisfactor.csv"), ("NB", "NBfactor.csv")]
variants = [("STAR-NN id", identity, identity), ("STAR-NN sqrt", sqrt, x -> x^2)]

# results[dataset, seed, variant, metric]; metrics: inforate, medianESS, time(s total), medianRhat
results = zeros(length(datasets), length(SEEDS), length(variants), 4)

for (di, (dname, fname)) in enumerate(datasets)
    mat = Matrix(CSV.read(joinpath(datadir, fname), DataFrame))[1:end, 2:end]
    N, M = size(mat)
    data = Dict("Y_NM" => Float64.(mat))
    for seed in SEEDS
        Random.seed!(seed)
        mask = rand(N, M) .< 0.2
        for (vi, (vname, g, g_inv)) in enumerate(variants)
            model = STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, g, g_inv)
            samples_lst = []
            t = @elapsed for c in 1:NCHAINS
                s = fit(model, copy(data), nsamples=NSAMPLES, nburnin=NBURNIN,
                        nthin=NTHIN, mask=mask, initseed=seed * 1000 + c, verbose=false)
                push!(samples_lst, s)
            end
            chain_mat = zeros(NSAMPLES, N * M, NCHAINS)
            for c in 1:NCHAINS, s in 1:NSAMPLES
                chain_mat[s, :, c] = vec(samples_lst[c][s]["U_NK"] * samples_lst[c][s]["V_KM"])
            end
            essv = median(ess_multichain(chain_mat))
            rh = median(rhat_split_multivariate(chain_mat))
            ir = evaluateInfoRate(model, data, vcat(samples_lst...), mask=mask, verbose=false)
            results[di, findfirst(==(seed), SEEDS), vi, :] = [ir, essv, t, rh]
            @printf("%s seed %d %-13s inforate %8.4f  ESS %7.1f  Rhat %.3f  %.1fs\n",
                    dname, seed, vname, ir, essv, rh, t)
            flush(stdout)
        end
    end
end

JLD.save(joinpath(@__DIR__, "quick_compare_results.jld"), "results", results)

# summary table alongside the 25-seed run that produced the published
# Table 1 (results_25.jld; verified to match Table 1 exactly)
old = load(joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/results_25.jld"), "results")
oldnames = ["Poisson", "MedPois", "NB", "MedNB", "STAR id", "STAR sqrt"]

println("\n===== info rate as in Table 1 (per-entry heldout LPPD; less negative = better) =====")
println("reference rows: 25 seeds (Table 1 source); STAR-NN rows: seeds 1:5")
@printf("%-13s", "model")
for (dname, _) in datasets
    @printf(" %18s", dname)
end
println()
for (mi, mname) in enumerate(oldnames)
    @printf("%-13s", mname)
    for di in 1:length(datasets)
        vals = old[di, :, mi, 1]
        @printf("   %8.2f +/- %.2f", mean(vals), 1.96 * std(vals) / sqrt(length(vals)))
    end
    println()
end
for (vi, (vname, _, _)) in enumerate(variants)
    @printf("%-13s", vname)
    for di in 1:length(datasets)
        vals = results[di, :, vi, 1]
        @printf("   %8.2f +/- %.2f", mean(vals), 1.96 * std(vals) / sqrt(length(vals)))
    end
    println()
end

println("\n===== median ESS(mu) / median Rhat(mu) / mean s per 100 it per chain =====")
iters = NBURNIN + NTHIN * NSAMPLES
for (vi, (vname, _, _)) in enumerate(variants)
    @printf("%-13s", vname)
    for di in 1:length(datasets)
        @printf("   %6.0f/%.2f/%.3f", mean(results[di, :, vi, 2]),
                mean(results[di, :, vi, 4]),
                mean(results[di, :, vi, 3]) / (NCHAINS * iters) * 100)
    end
    println()
end
