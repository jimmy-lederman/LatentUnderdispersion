# Floor-binned STAR-NN (STARMFNNF) on CMP, Poisson, NB datasets (GC already
# done in test_floor_fix.jl), seeds 1:5, standard settings — completes the
# 4-DGP comparison for the corrected binning convention.
#
# Usage: julia --project=. revision2_experiments/star_nonneg/floor_all_datasets.jl

include("../../../models/STARmodels/revision2/STARMFNNfloor.jl")
include("../../../revison_experiments/mcmc_stuff.jl")
using CSV, DataFrames
using Random
using Statistics
using Printf

datadir = joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/data")
datasets = [("CMP", "CMPfactor.csv"), ("Poisson", "Poisfactor.csv"), ("NB", "NBfactor.csv")]
K = 3

for (dname, fname) in datasets
    mat = Matrix(CSV.read(joinpath(datadir, fname), DataFrame))[1:end, 2:end]
    N, M = size(mat)
    data = Dict("Y_NM" => mat)
    for (g, g_inv, label) in [(identity, identity, "STAR-NNF id"), (sqrt, x -> x^2, "STAR-NNF sqrt")]
        irs = Float64[]
        for seed in 1:5
            Random.seed!(seed)
            mask = rand(N, M) .< 0.2
            model = STARMFNNF(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, g, g_inv)
            samples_lst = []
            t = @elapsed for ch in 1:4
                s = fit(model, copy(data); nsamples=500, nburnin=5000, nthin=5,
                        mask=mask, initseed=seed * 1000 + ch, verbose=false)
                push!(samples_lst, s)
            end
            allsamples = vcat(samples_lst...)
            chain_mat = zeros(500, N * M, 4)
            for ch in 1:4, s in 1:500
                chain_mat[s, :, ch] = vec(samples_lst[ch][s]["U_NK"] * samples_lst[ch][s]["V_KM"])
            end
            ir = evaluateInfoRate(model, data, allsamples, mask=mask, verbose=false)
            push!(irs, ir)
            @printf("%-8s seed %d %-14s ir %8.4f | ESS med %6.0f maxR %.3f | %.0fs\n",
                    dname, seed, label, ir, median(ess_multichain(chain_mat)),
                    maximum(rhat_split_multivariate(chain_mat)), t)
            flush(stdout)
        end
        @printf(">> %-8s %-14s mean ir %8.4f +/- %.4f\n", dname, label,
                mean(irs), 1.96 * std(irs) / sqrt(5))
        flush(stdout)
    end
end
