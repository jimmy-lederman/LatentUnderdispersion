# Factor-recovery heatmaps (Figure 7b style) for the floor-binned STAR-NN,
# alongside MedPois and the Gaussian-prior STAR, on the CMP dataset.
# Full-data fits (no mask), notebook settings (500 samples, 5000 warmup,
# nthin=1, 4 chains). Factor alignment as in revisionfactorshow.ipynb
# (permutation matching on |correlation| within/across chains) but with exact
# brute-force over all K!=6 permutations instead of the Hungarian package.
# Posterior-mean U matrices, aligned to the TRUE factors, are written to
# factor_heatmaps/ as CSVs for rendering by make_factor_heatmaps.py.
#
# Usage: julia --project=. revision2_experiments/star_nonneg/factor_heatmaps.jl

include("../../../models/STARmodels/revision2/STARMFNNfloor.jl")
include("../../../models/STARmodels/STARMF.jl")
include("../../../models/other_models/OrderStatisticPoissonMFprior.jl")
include("../../../revison_experiments/mcmc_stuff.jl")
using CSV, DataFrames
using Combinatorics
using Random
using Statistics
using DelimitedFiles
using Printf

const NSAMPLES = 500
const NBURNIN = 5000
const NTHIN = 1
const NCHAINS = 4
const K = 3

# exact permutation alignment on |cor| (K=3 -> 6 permutations)
function best_perm(U_ref, U_target)
    S = abs.(cor(U_ref, U_target))
    best, bestp = -Inf, collect(1:K)
    for p in permutations(1:K)
        sc = sum(S[k, p[k]] for k in 1:K)
        if sc > best
            best, bestp = sc, collect(p)
        end
    end
    return bestp
end

align_to(U_ref, U_target) = U_target[:, best_perm(U_ref, U_target)]

datadir = joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/data")
mat = Matrix(CSV.read(joinpath(datadir, "CMPfactor.csv"), DataFrame))[1:end, 2:end]
N, M = size(mat)
data = Dict("Y_NM" => mat)

Utrue_raw = Matrix(CSV.read(joinpath(datadir, "CMPU_NK2.csv"), DataFrame))[1:end, 2:end]
Utrue = size(Utrue_raw, 1) == N ? Float64.(Utrue_raw) : Float64.(permutedims(Utrue_raw))
@assert size(Utrue) == (N, K)

outdir = joinpath(@__DIR__, "factor_heatmaps")
mkpath(outdir)
writedlm(joinpath(outdir, "true.csv"), Utrue, ',')

models = [
    ("MedPois",       () -> OrderStatisticPoissonMF(N, M, K, 1.0, 1.0, 1.0, 0.01, 15, 2, 0.5)),
    ("STAR_gauss_id", () -> STARMF(N, M, K, 1.0, 1.0, identity, identity)),
    ("STARNNF_id",    () -> STARMFNNF(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity)),
    ("STARNNF_sqrt",  () -> STARMFNNF(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, sqrt, x -> x^2)),
]

for (mname, makemodel) in models
    Random.seed!(1)
    model = makemodel()
    U_all = zeros(NCHAINS * NSAMPLES, N, K)
    t = @elapsed for ch in 1:NCHAINS
        s = fit(model, copy(data); nsamples=NSAMPLES, nburnin=NBURNIN, nthin=NTHIN,
                mask=nothing, initseed=1000 * ch, verbose=false)
        for i in 1:NSAMPLES
            U_all[(ch-1)*NSAMPLES+i, :, :] = s[i]["U_NK"]
        end
    end
    # within-chain alignment to each chain's first sample, then across chains
    for ch in 1:NCHAINS
        lo = (ch - 1) * NSAMPLES + 1
        ref = U_all[lo, :, :]
        for s in lo:(ch*NSAMPLES)
            U_all[s, :, :] = align_to(ref, U_all[s, :, :])
        end
    end
    ref = U_all[1, :, :]
    for ch in 2:NCHAINS
        lo = (ch - 1) * NSAMPLES + 1
        p = best_perm(ref, dropdims(mean(U_all[lo:(ch*NSAMPLES), :, :], dims=1), dims=1))
        for s in lo:(ch*NSAMPLES)
            U_all[s, :, :] = U_all[s, :, :][:, p]
        end
    end
    Umean = dropdims(mean(U_all, dims=1), dims=1)
    # final permutation to match the TRUE factors for display
    Umean = align_to(Utrue, Umean)
    writedlm(joinpath(outdir, "$(mname).csv"), Umean, ',')
    # quantitative recovery: mean matched cosine similarity to truth
    cs = mean(abs(dot(Utrue[:, k], Umean[:, k])) / (norm(Utrue[:, k]) * norm(Umean[:, k])) for k in 1:K)
    @printf("%-14s fit %.0fs | mean matched cosine similarity to truth: %.4f\n", mname, t, cs)
    flush(stdout)
end
println("done")
