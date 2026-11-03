# Compare the classical simplex-Gibbs U update (eliminate coordinate N,
# scan i = 1:N-1; Altmann et al. 2014) against our randomized-pair variant.
#  1. correctness: isolated-update KS invariance test for :classical
#  2. efficiency: both modes on CMP and GC (floor binning, standard settings),
#     ESS/R-hat on mu and on U entries, heldout info rate, time.
#
# Usage: julia --project=. revision2_experiments/star_nonneg/compare_classical_U.jl

include("../../../models/STARmodels/revision2/STARMFNNfloor.jl")
include("../../../revison_experiments/mcmc_stuff.jl")
using CSV, DataFrames
using Random
using Statistics
using Printf

# ---------- 1. isolated invariance test for :classical ----------
function ks_pvalue(x, y)
    n1, n2 = length(x), length(y)
    xs = sort(x); ys = sort(y)
    i = j = 1; dmax = 0.0
    while i <= n1 && j <= n2
        if xs[i] <= ys[j]; i += 1 else j += 1 end
        dmax = max(dmax, abs((i - 1) / n1 - (j - 1) / n2))
    end
    lam = (sqrt(n1 * n2 / (n1 + n2)) + 0.12 + 0.11 / sqrt(n1 * n2 / (n1 + n2))) * dmax
    return clamp(2 * sum((-1)^(k - 1) * exp(-2 * k^2 * lam^2) for k in 1:100), 0, 1)
end

let
    N, M, K = 6, 5, 2
    model = STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity)
    Random.seed!(11)
    nsamp, nthin = 3000, 30
    fU = zeros(nsamp, N, K); bU = zeros(nsamp, N, K)
    for r in 1:nsamp
        ~, sF = forward_sample(model)
        fU[r, :, :] = sF["U_NK"]
        data, st = forward_sample(model)
        Y = copy(data["Y_NM"]); U = copy(st["U_NK"]); V = copy(st["V_KM"]); s2 = st["sigma2"]
        Mu = U * V; Z = zeros(N, M)
        for it in 1:nthin
            update_Z!(model, Y, Z, Mu, s2, nothing)
            update_U!(model, U, V, Z, Mu, s2, mode=:classical)
        end
        bU[r, :, :] = U
    end
    ps = Float64[]
    for i in [1, N], k in [1, K]
        push!(ps, ks_pvalue(fU[:, i, k], bU[:, i, k]))
    end
    push!(ps, ks_pvalue([var(vec(fU[r, :, :])) for r in 1:nsamp],
                        [var(vec(bU[r, :, :])) for r in 1:nsamp]))
    @printf("classical U update isolated KS: min p = %.4f, Bonferroni = %.4f -> %s\n\n",
            minimum(ps), min(1, minimum(ps) * length(ps)),
            minimum(ps) * length(ps) > 0.05 ? "PASS" : "FAIL")
    flush(stdout)
end

# ---------- 2. head-to-head on CMP and GC ----------
const NSAMPLES = 500
const NBURNIN = 5000
const NTHIN = 5
const NCHAINS = 4
const KF = 3

function run_chain(model, data, mask, initseed, mode)
    Random.seed!(initseed)
    state = sample_prior(model)
    Y = copy(data["Y_NM"]); U = copy(state["U_NK"]); V = copy(state["V_KM"]); s2 = state["sigma2"]
    Mu = U * V; Z = zeros(model.N, model.M)
    shim = STARMFNN(model.N, model.M, model.K, model.a, model.c, model.d,
                    model.a0, model.b0, model.g, model.g_inv)
    keep = []
    for s in 1:(NBURNIN + NTHIN * NSAMPLES)
        update_Z_floor!(model, Y, Z, Mu, s2, mask)
        update_U!(shim, U, V, Z, Mu, s2, mode=mode)
        update_V!(shim, U, V, Z, Mu, s2)
        s2 = update_sigma2(shim, Z, Mu)
        if s > NBURNIN && s % NTHIN == 0
            push!(keep, Dict("U_NK" => copy(U), "V_KM" => copy(V), "sigma2" => s2))
        end
    end
    return keep
end

datadir = joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/data")
for (dname, fname) in [("CMP", "CMPfactor.csv"), ("GC", "GCfactor.csv")]
    mat = Matrix(CSV.read(joinpath(datadir, fname), DataFrame))[1:end, 2:end]
    N, M = size(mat)
    data = Dict("Y_NM" => mat)
    for mode in [:random, :classical]
        for seed in 1:3
            Random.seed!(seed)
            mask = rand(N, M) .< 0.2
            model = STARMFNNF(N, M, KF, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity)
            chains = []
            t = @elapsed for ch in 1:NCHAINS
                push!(chains, run_chain(model, data, mask, seed * 1000 + ch, mode))
            end
            chain_mu = zeros(NSAMPLES, N * M, NCHAINS)
            chain_u = zeros(NSAMPLES, N * KF, NCHAINS)
            for ch in 1:NCHAINS, s in 1:NSAMPLES
                chain_mu[s, :, ch] = vec(chains[ch][s]["U_NK"] * chains[ch][s]["V_KM"])
                chain_u[s, :, ch] = vec(chains[ch][s]["U_NK"])
            end
            essmu = ess_multichain(chain_mu); essu = ess_multichain(chain_u)
            rmu = rhat_split_multivariate(chain_mu)
            ir = evaluateInfoRate(model, data, vcat(chains...), mask=mask, verbose=false)
            @printf("%-4s %-10s seed %d | ir %8.4f | ESSmu med %5.0f min %4.0f | ESS_U med %5.0f min %4.0f | maxRmu %.3f | %4.1fs\n",
                    dname, mode, seed, ir, median(essmu), minimum(essmu),
                    median(essu), minimum(essu), maximum(rmu), t)
            flush(stdout)
        end
    end
end
