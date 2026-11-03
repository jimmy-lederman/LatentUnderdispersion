# Smoke run: fit STAR-NN to the CMP factor dataset from Section 6.3 with a
# 20% heldout mask (same construction as the factor experiment) and report
# heldout information rate, ESS/R-hat on identifiable functionals (fitted
# means mu_ij and heldout log-density), and per-chain timing. The Gaussian
# STAR (g = identity) is run alongside as a reference point.
#
# Usage: julia --project=. revision2_experiments/star_nonneg/smoke_run.jl

include("../../../models/STARmodels/revision2/STARMFNN.jl")
include("../../../models/STARmodels/STARMF.jl")
include("../../../revison_experiments/mcmc_stuff.jl")
using CSV, DataFrames
using Random
using Statistics
using Printf

const NSAMPLES = 500
const NBURNIN = 5000
const NTHIN = 5
const NCHAINS = 4

mat = Matrix(CSV.read(joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/data/CMPfactor.csv"), DataFrame))[1:end, 2:end]
N, M = size(mat)
K = 3
data = Dict("Y_NM" => Float64.(mat))
Random.seed!(1)
mask = rand(N, M) .< 0.2

function run_model(model, label)
    Random.seed!(2024)
    samples_lst = []
    times = Float64[]
    for c in 1:NCHAINS
        t = @elapsed s = fit(model, copy(data), nsamples=NSAMPLES, nburnin=NBURNIN,
                             nthin=NTHIN, mask=mask, initseed=1000 * c, verbose=false)
        push!(samples_lst, s)
        push!(times, t)
    end

    # ESS / R-hat on identifiable functionals: fitted means mu_ij
    chain_mat = zeros(NSAMPLES, N * M, NCHAINS)
    for c in 1:NCHAINS
        for s in 1:NSAMPLES
            chain_mat[s, :, c] = vec(samples_lst[c][s]["U_NK"] * samples_lst[c][s]["V_KM"])
        end
    end
    essv = ess_multichain(chain_mat)
    rh = rhat_split_multivariate(chain_mat)

    allsamples = vcat(samples_lst...)
    ir = evaluateInfoRate(model, data, allsamples, mask=mask, verbose=false)

    iters = NBURNIN + NTHIN * NSAMPLES
    @printf("%-22s inforate = %8.4f | median ESS(mu) = %7.1f / %d | median Rhat(mu) = %.3f | %.3f s/100 it/chain\n",
            label, ir, median(essv), NSAMPLES * NCHAINS, median(rh),
            mean(times) / iters * 100)
end

println("CMP factor data ($(N)x$(M)), 20% heldout, $NCHAINS chains x ($NBURNIN warmup + $(NTHIN)x$NSAMPLES thinned)")
run_model(STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity), "STAR-NN g=identity")
run_model(STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, sqrt, x -> x^2), "STAR-NN g=sqrt")
run_model(STARMF(N, M, K, 1.0, 1.0, identity, identity), "STAR (Gaussian) g=id")
