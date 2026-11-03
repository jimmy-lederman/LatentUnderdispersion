# Why the hierarchical Gamma rate is decisive in Section 6.3 but not in 6.2.
#
# In every one of these models the size/scale parameter is drawn from
#     Gamma(shape = c + <augmented counts>,  rate = <prior rate> + <likelihood term>)
# so the prior rate only matters to the extent that it is a non-negligible share
# of the total rate. This script prints that share for the 6.2 univariate NB model
# and the 6.3 matrix NB model at their real configurations, using the posterior
# draws themselves rather than back-of-envelope numbers.
#
#   6.2 univariate:  post_rate = b + N*D*log(1/p)          (r is a single scalar)
#   6.3 matrix:      post_rate = d + D*log(1/p)            (V has K*M entries,
#                    with U Dirichlet-normalized so there is no N multiplier)
#
# Usage: julia --project=. revision2_experiments/param_recovery/rate_decomposition.jl [iters]

include("../../../../models/other_models/OrderStatisticNegBinUnivariate1.jl")
include("../../../../models/other_models/OrderStatisticNegBinMF.jl")
using CSV, DataFrames
using Random, Statistics, Printf

const ITERS = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3000
const BURN = ITERS ÷ 2

println("Share of the Gamma posterior rate contributed by the PRIOR rate.")
println("A hierarchical prior rate can only change the answer if this share is")
println("appreciable; where it is ~1e-5 the hyperprior is arithmetically inert.\n")

# ---------------------------------------------------------- 6.2 univariate NB
println("--- Section 6.2, OrderStatisticNegBinUnivariate (N=500, D=5) ---")
@printf("%-6s %-6s %12s %14s %14s %10s\n",
        "type", "p*", "E[b | r]", "b term", "N*D*log(1/p)", "b share")
for type in [1, 2, 3], ptrue in [0.25, 0.5, 0.75]
    D = 5; j = type == 1 ? 1 : (type == 2 ? div(D,2)+1 : D)
    rtrue = 50.0*ptrue/(1-ptrue)
    Random.seed!(20250809 + 13type + round(Int, 100ptrue))
    Y = rand(OrderStatistic(NegativeBinomial(rtrue, ptrue), D, j), 500)
    data = Dict("Y_NM" => reshape(Y, :, 1))
    m = OrderStatisticNegBinUnivariate(500, 1, 1.0, 0.01, 1.0, 1.0, D, j)

    Random.seed!(7)
    st = sample_prior(m)
    bs = Float64[]; liks = Float64[]
    for s in 1:ITERS
        ~, st = backward_sample(m, data, st)
        if s > BURN
            # hierarchical draw the rate WOULD take, given this r
            push!(bs, sample_rate_hyper([st["mu"]], m.a))
            push!(liks, m.N * m.D * log(1/st["p"]))
        end
    end
    bm = mean(bs); lm = mean(liks)
    @printf("%-6d %-6.2f %12.4f %14.4f %14.1f %9.2e\n",
            type, ptrue, bm, bm, lm, bm/(bm + lm))
end

# ------------------------------------------------------------- 6.3 matrix NB
println("\n--- Section 6.3, OrderStatisticNegBinMF (NBfactor.csv, K=3, D=3 j=2) ---")
datadir = joinpath(@__DIR__, "../../../../revison_experiments/factorexperiment/data")
mat = Matrix(CSV.read(joinpath(datadir, "NBfactor.csv"), DataFrame))[1:end, 2:end]
N, M = size(mat); K = 3
dataM = Dict("Y_NM" => mat)
mM = OrderStatisticNegBinMF(N, M, K, 1.0, 1.0, 1.0, 0.01, 1.0, 1.0, 3, 2)

function matrun(m, data)
    Random.seed!(7)
    st = sample_prior(m)
    bs = Float64[]; liks = Float64[]
    for s in 1:ITERS
        ~, st = backward_sample(m, data, st)
        if s > BURN
            # this model already carries the hierarchical rate as state["d"]
            push!(bs, st["d"])
            push!(liks, m.D * log(1/st["p"]))
        end
    end
    return mean(bs), mean(liks)
end
bm, lm = matrun(mM, dataM)
@printf("%-13s %12s %14s %14s %10s\n", "", "E[d | V]", "d term", "D*log(1/p)", "d share")
@printf("%-13s %12.4f %14.4f %14.4f %9.2e\n", "matrix NB", bm, bm, lm, bm/(bm + lm))
