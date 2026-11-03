# Validate + evaluate the floor-binning fix for constrained STAR:
#  1. quick Schein joint-distribution check of the STARMFNNF kernel
#  2. GC fit, seeds 1:5: overall + tercile info rates, sigma2, zero-cell P(Y=0)
#
# Usage: julia --project=. revision2_experiments/star_nonneg/test_floor_fix.jl

include("../../../models/STARmodels/revision2/STARMFNNfloor.jl")
include("../../../revison_experiments/mcmc_stuff.jl")
using CSV, DataFrames
using Random
using Statistics
using Printf

# ---- 1. Schein validation (i.i.d.-valid) ----
println("== schein validation of floor-binning kernel ==")
for (g, g_inv, label) in [(identity, identity, "identity"), (sqrt, x -> x^2, "sqrt")]
    model = STARMFNNF(6, 5, 2, 1.0, 1.0, 0.01, 1.0, 1.0, g, g_inv)
    Random.seed!(42)
    f, b = scheinTest(model, ["U_NK", "V_KM", "sigma2"], nsamples=2000, nthin=10)
    pvals = Float64[]
    for (key, funcs) in [("U_NK", [x -> var(vec(x)), maximum, x -> x[1, 1]]),
                         ("V_KM", [x -> mean(vec(x)), x -> var(vec(x)), x -> x[1, 1]])]
        for fn in funcs
            push!(pvals, gewekepvalue([fn(s) for s in f[key]], [fn(s) for s in b[key]]))
        end
    end
    push!(pvals, gewekepvalue(Float64.(f["sigma2"]), Float64.(b["sigma2"])))
    push!(pvals, gewekepvalue(log.(Float64.(f["sigma2"])), log.(Float64.(b["sigma2"]))))
    bonf = min(1.0, minimum(pvals) * length(pvals))
    @printf("  %s: min p = %.4f, Bonferroni = %.4f -> %s\n", label, minimum(pvals), bonf,
            bonf > 0.05 ? "PASS" : "FAIL")
    flush(stdout)
end

# ---- 2. GC evaluation ----
datadir = joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/data")
mat = Matrix(CSV.read(joinpath(datadir, "GCfactor.csv"), DataFrame))[1:end, 2:end]
N, M = size(mat)
data = Dict("Y_NM" => mat)
K = 3
vals = vec(mat)
cut1 = quantile(vals, 1 / 3); cut2 = quantile(vals, 2 / 3)

println("\n== GC evaluation, floor-binned STAR-NN (reference ceil results in gc_anomaly.log) ==")
for (g, g_inv, label) in [(identity, identity, "STAR-NNF id"), (sqrt, x -> x^2, "STAR-NNF sqrt")]
    for seed in 1:5
        Random.seed!(seed)
        mask = rand(N, M) .< 0.2
        model = STARMFNNF(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, g, g_inv)
        samples_lst = []
        for ch in 1:4
            s = fit(model, copy(data); nsamples=500, nburnin=5000, nthin=5,
                    mask=mask, initseed=seed * 1000 + ch, verbose=false)
            push!(samples_lst, s)
        end
        allsamples = vcat(samples_lst...)
        S = length(allsamples)
        ir = evaluateInfoRate(model, data, allsamples, mask=mask, verbose=false)
        irsplit = evaluateInfoRateSplit3(model, data, allsamples, mask=mask,
                                         verbose=false, cutoff1=cut1, cutoff2=cut2)
        sig = [allsamples[s]["sigma2"] for s in 1:S]
        # mean predictive P(Y=0) on true-zero heldout cells
        p0s = Float64[]
        for i in 1:N, j in 1:M
            if mask[i, j] && mat[i, j] == 0
                lliks = [evalulateLogLikelihood(model, allsamples[s], data, nothing, i, j) for s in 1:S]
                push!(p0s, exp(logsumexpvec(lliks) - log(S)))
            end
        end
        @printf("seed %d %-14s ir %8.4f | terciles %8.4f %8.4f %8.4f | sigma2 %.2f | mean P(Y=0|y=0) %.3f\n",
                seed, label, ir, irsplit[1], irsplit[2], irsplit[3], mean(sig), mean(p0s))
        flush(stdout)
    end
end
