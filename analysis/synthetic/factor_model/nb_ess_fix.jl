# Corrected ESS/R-hat for the NB-parent models: the identified mean is
# mu*_ij = (UV)_ij * (1-p)/p  (Y ~ NegativeBinomial(UV, p), Distributions.jl
# convention), not (UV)_ij alone — UV trades off against p along the alpha-p
# ridge, so ESS on raw UV conflates non-identifiability with poor mixing.
# Refits NB and MedNB on all four current datasets, seeds 1:5, and reports
# diagnostics on BOTH functionals side by side.
#
# Usage: julia --project=. --threads=4 revision2_experiments/star_nonneg/nb_ess_fix.jl

include("../../../models/other_models/OrderStatisticNegBinMF.jl")
include("../../../models/other_models/NegBinMF.jl")
include("../../../revison_experiments/mcmc_stuff.jl")
using CSV, DataFrames
using Random
using Statistics
using Printf

const NSAMPLES = 500
const NBURNIN = 5000
const NTHIN = 5
const NCHAINS = 4
const K = 3
const a = 1.0; const b = 1.0; const c = 1.0; const d = 0.01
const alpha0 = 1.0; const beta0 = 1.0

datadir = joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/data")
datasets = [("CMP", "CMPfactor.csv"), ("GC", "GCfactor.csv"),
            ("Poisson", "Poisfactor.csv"), ("NB", "NBfactor.csv")]

for (dname, fname) in datasets
    mat = Matrix(CSV.read(joinpath(datadir, fname), DataFrame))[1:end, 2:end]
    N, M = size(mat)
    data = Dict("Y_NM" => mat)
    for (mname, makemodel) in [("NB", () -> NegBinMF(N, M, K, a, b, c, d, alpha0, beta0)),
                               ("MedNB", () -> OrderStatisticNegBinMF(N, M, K, a, b, c, d, alpha0, beta0, 3, 2))]
        for seed in 1:5
            Random.seed!(seed)
            mask = rand(N, M) .< 0.2
            model = makemodel()
            samples_lst = []
            t = @elapsed for ch in 1:NCHAINS
                s = fit(model, copy(data); nsamples=NSAMPLES, nburnin=NBURNIN,
                        nthin=NTHIN, mask=mask, initseed=seed * 1000 + ch,
                        verbose=false, griddy=true)
                push!(samples_lst, s)
            end
            chain_uv = zeros(NSAMPLES, N * M, NCHAINS)
            chain_mu = zeros(NSAMPLES, N * M, NCHAINS)
            for ch in 1:NCHAINS, s in 1:NSAMPLES
                st = samples_lst[ch][s]
                uv = vec(st["U_NK"] * st["V_KM"])
                chain_uv[s, :, ch] = uv
                chain_mu[s, :, ch] = uv .* (1 - st["p"]) ./ st["p"]
            end
            essuv = ess_multichain(chain_uv); rhuv = rhat_split_multivariate(chain_uv)
            essmu = ess_multichain(chain_mu); rhmu = rhat_split_multivariate(chain_mu)
            @printf("%-8s %-6s seed %d | raw UV: ESS med %5.0f maxR %.3f | mean UV(1-p)/p: ESS med %5.0f min %5.0f maxR %.3f | ESS/s %6.1f | %.0fs\n",
                    dname, mname, seed, median(essuv), maximum(rhuv),
                    median(essmu), minimum(essmu), maximum(rhmu), median(essmu) / t, t)
            flush(stdout)
        end
    end
end
