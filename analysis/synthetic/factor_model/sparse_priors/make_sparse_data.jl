# Sparse-factor DGP for the non-conjugacy experiment.
#
# The Section 6.3 data uses Gamma shapes of 1 (base) and 100 (boost), which
# gives DENSE, blocky loadings. Here the same block layout is generated with
# concentrations BELOW one, so most loadings sit near zero and a few carry all
# the mass. Sparse priors of this kind are the regime where the choice of
# hyperparameter actually changes inference (cf. Wallach, Mimno & McCallum,
# "Rethinking LDA: Why Priors Matter", 2009).
#
# Why this DGP is the interesting one: fitting it well wants a Dirichlet
# concentration a < 1 and a gamma shape c < 1. The order statistic models take
# those for free -- theta | counts is Dirichlet(a + counts) and phi | counts is
# Gamma(c + counts, ...) whatever a and c are. STAR-NN's Gibbs updates are exact
# ONLY at a = c = 1 (see models/STARmodels/revision2/STARMFNN.jl): away from that
# point the mass-shift conditional picks up t^(a-1)(s-t)^(a-1) and the weight
# conditional picks up t^(c-1), neither of which is normal. Sparsity is the
# sharp case because those factors blow up at the boundary, exactly where a
# Gaussian proposal has no mass.
#
# Conventions match revison_experiments/factorexperiment/data: contiguous
# blocks, columns of U on the simplex, CSVs with an R-style index column, U and
# V stored K x N and K x M.
#
# Usage: WRITE=1 PREFIX=SparsePois NU=1 RATE=0.17 julia --project=../../../.. make_sparse_data.jl [seeds...]
# RATE=0.17 puts the count level at Y mean ~1.8 with ~69% zeros, matching both
# the Section 6.3 dense data and the superseded fixed SparsePois matrix.
# Default seeds are 1..25, one dataset per replicate (design B).

using Random, Distributions, Printf, CSV, DataFrames, SpecialFunctions, Statistics

const N, M, K = 20, 20, 3
# Overridable from the environment so the sparsity level can be calibrated
# without editing the file: NU, A_HI, A_LO, C_HI, C_LO, RATE.
env(k, d) = parse(Float64, get(ENV, k, string(d)))
const NU = env("NU", 2.0)               # CMP exponent; > 1 is underdispersed
# Sparsity in U is imposed by an explicit SUPPORT rather than by a tiny
# Dirichlet concentration. A concentration below one over all 20 rows is
# degenerate: it puts 60-85% of a factor's mass on a single row, which is a
# spike, not a sparse factor. Instead each factor is active on SU rows inside
# its block, roughly evenly (Dirichlet(1) over the support), and negligible
# elsewhere -- the regime a sparse prior is actually designed for.
const SU = Int(env("SU", 4))            # active rows per factor
const A_ON, A_OFF = env("A_ON", 1.0), env("A_OFF", 0.002)
# V stays comparatively dense: sparse U times sparse V leaves mu at zero almost
# everywhere (80%+ empty), which is a degenerate matrix rather than a sparse one.
# The off-block weight supplies the background level.
const C_HI, C_LO = env("C_HI", 5.0), env("C_LO", 0.5)     # gamma shape in/out
const RATE = env("RATE", 0.045)         # gamma rate; matches the dense data's mu level
# Output prefix, so a higher-count variant can be written alongside the base one
# without clobbering it. RATE = 0.0045 gives ~10x the counts, which is what STAR
# needs before it converges under a sparse prior (see PLAN.md).
const PREFIX = get(ENV, "PREFIX", "SparseCMP")

blockof(i, n, k) = min(k, div((i - 1) * k, n) + 1)

"Exact draw from CMP(lambda, nu) by inverse CDF on an adaptive support."
function rand_cmp(rng, lambda, nu)
    lambda <= 0 && return 0
    ymax = max(50, ceil(Int, 12 * lambda^(1 / nu)))
    lp = [y * log(lambda) - nu * loggamma(y + 1.0) for y in 0:ymax]
    lp .-= maximum(lp)
    p = exp.(lp); p ./= sum(p)
    u, c = rand(rng), 0.0
    for y in 0:ymax
        c += p[y + 1]
        u <= c && return y
    end
    return ymax
end

"One replicate: loadings, weights and counts from a single seed."
function gen(seed)
    rng = MersenneTwister(seed)
    U = zeros(N, K); V = zeros(K, M)
    support = Dict{Int,Vector{Int}}()
    for k in 1:K
        inblock = [i for i in 1:N if blockof(i, N, K) == k]
        support[k] = sort(shuffle(rng, inblock)[1:min(SU, length(inblock))])
        U[:, k] = rand(rng, Dirichlet([i in support[k] ? A_ON : A_OFF for i in 1:N]))
        for j in 1:M
            V[k, j] = rand(rng, Gamma(blockof(j, M, K) == k ? C_HI : C_LO, 1 / RATE))
        end
    end
    Mu = U * V
    Y = [rand_cmp(rng, Mu[i, j], NU) for i in 1:N, j in 1:M]
    return U, V, Mu, Y, support
end

# Design B, matching the Section 6.3 sweep: each replicate is a FRESH dataset,
# not a fresh heldout mask on one fixed dataset, so the reported spread is over
# datasets. Files are named <PREFIX>_{Y,U_NK,V_KM}_<seed>.csv, mirroring
# star_nonneg/gen/data. The legacy single-dataset files (<PREFIX>factor.csv etc.)
# are left in place; they back the superseded fixed-data grid.
seeds = isempty(ARGS) ? collect(1:25) : parse.(Int, ARGS)

d = joinpath(@__DIR__, "..", "..", "..", "..", "output", "synthetic", "factor_model", "sparse_priors", "data")
write_out = get(ENV, "WRITE", "0") == "1"
write_out && mkpath(d)
wr(path, A) = CSV.write(path, DataFrame(hcat(string.(1:size(A, 1)), A),
                                        ["", ["V$(j)" for j in 1:size(A, 2)]...]))

@printf("%s | SU=%d a_on=%.2f a_off=%.3f c=(%.2f,%.2f) rate=%.3f nu=%.1f | %d replicate(s)\n",
        PREFIX, SU, A_ON, A_OFF, C_HI, C_LO, RATE, NU, length(seeds))
ymeans = Float64[]; yzeros = Float64[]; vmr = Float64[]
for seed in seeds
    U, V, Mu, Y, support = gen(seed)
    push!(ymeans, mean(Y)); push!(yzeros, 100 * mean(Y .== 0))
    push!(vmr, var(Y) / mean(Y))
    @printf("  seed %3d | mu mean %6.2f | Y mean %5.2f var/mean %5.2f max %4d zeros %4.1f%% | U<0.01 %4.1f%%\n",
            seed, mean(Mu), mean(Y), var(Y) / mean(Y), maximum(Y),
            100 * mean(Y .== 0), 100 * mean(U .< 0.01))
    if write_out
        wr(joinpath(d, "$(PREFIX)_Y_$(seed).csv"), Y)
        wr(joinpath(d, "$(PREFIX)_U_NK_$(seed).csv"), permutedims(U))
        wr(joinpath(d, "$(PREFIX)_V_KM_$(seed).csv"), V)
    end
end
@printf("across replicates: Y mean %.2f (%.2f-%.2f), zeros %.1f%% (%.1f-%.1f), var/mean %.2f\n",
        mean(ymeans), minimum(ymeans), maximum(ymeans),
        mean(yzeros), minimum(yzeros), maximum(yzeros), mean(vmr))
write_out && println("wrote data/$(PREFIX)_{Y,U_NK,V_KM}_<seed>.csv for $(length(seeds)) seeds")
