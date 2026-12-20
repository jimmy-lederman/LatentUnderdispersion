# One cell of the non-conjugacy experiment: (dataset, model, a=c, seed).
#
# Every model is given the SAME Dirichlet concentration a and gamma shape c.
# The order statistic and Poisson models absorb them into conjugate draws --
# Dirichlet(a + counts) and Gamma(c + counts, ...) -- at no cost. STAR-NN must
# fall back to MH or slice for both updates. STAR-G is the control: its Gaussian
# priors have no a or c, so it is unaffected by construction.
#
# Usage: julia --project=../../../.. run_sparse_cells.jl <dataset> <model> <ac> <seed> [nsamples nburnin nchains]
#   dataset: SparseCMP | CMP
#   model:   poisson | medpois | starnn_slice | starnn_mh | star_g

include("../../../../models/factormodels/PoissonMF.jl")
include("../../../../models/factormodels/OrderStatisticPoissonMF.jl")
include("../../../../models/factormodels/STARMFG.jl")
include("../../../../models/factormodels/STARMFNN.jl")
include("../../../../revison_experiments/mcmc_stuff.jl")
import MCMCDiagnosticTools as MCD      # qualified: mcmc_stuff.jl defines its own `ess`
using CSV, DataFrames, Random, Statistics, LinearAlgebra, Printf, Combinatorics

const HERE = @__DIR__
# Grid output lives under output/, with every other run output. SWEEPDIR overrides.
const SWEEP = get(ENV, "SWEEPDIR",
    abspath(joinpath(@__DIR__, "..", "..", "..", "..", "output", "synthetic", "factor_model", "sparse_priors")))

DATA = Dict(
  "SparseCMP" => (joinpath(SWEEP, "data/SparseCMPfactor.csv"), joinpath(SWEEP, "data/SparseCMPU_NK.csv")),
  "SparsePois"=> (joinpath(SWEEP, "data/SparsePoisfactor.csv"), joinpath(SWEEP, "data/SparsePoisU_NK.csv")),
  "SparseHi"  => (joinpath(SWEEP, "data/SparseHifactor.csv"), joinpath(SWEEP, "data/SparseHiU_NK.csv")),
  # Unused by Table D.3, which runs on SparsePois/SparsePoisHi. The revision-1 data
  # this entry points at does not ship.
  "CMP"       => (joinpath(HERE, "../../../../revison_experiments/factorexperiment/data/CMPfactor.csv"),
                  joinpath(HERE, "../../../../revison_experiments/factorexperiment/data/CMPU_NK2.csv")))

readm(f) = Matrix(CSV.read(f, DataFrame))[1:end, 2:end]

# Design B (matches the Section 6.3 sweep): each replicate is its own dataset,
# written by make_sparse_data.jl as <ds>_{Y,U_NK}_<seed>.csv. Datasets without
# per-seed files (the dense CMP control) fall back to the single fixed matrix in
# DATA, where the seed varies only the heldout mask and the chain inits.
function datafiles(ds, seed)
    yb = joinpath(SWEEP, "data", "$(ds)_Y_$(seed).csv")
    ub = joinpath(SWEEP, "data", "$(ds)_U_NK_$(seed).csv")
    isfile(yb) && isfile(ub) && return (yb, ub, true)
    haskey(DATA, ds) || error("no per-seed data for $ds seed $seed and no fixed dataset")
    return (DATA[ds][1], DATA[ds][2], false)
end

function build(mname, ac, N, M, K)
    if mname == "poisson";      return PoissonMF(N, M, K, ac, 1.0, ac, 0.01)
    elseif mname == "medpois";  return OrderStatisticPoissonMF(N, M, K, ac, 1.0, ac, 0.01, 9, 2, 0.5)   # Dmax 9, as in Section 6.3
    elseif mname == "starnn_slice";      return STARMFNN(N, M, K, ac, ac, 0.01, 1.0, 1.0, identity, identity, :slice)
    elseif mname == "starnn_mh";         return STARMFNN(N, M, K, ac, ac, 0.01, 1.0, 1.0, identity, identity, :mh)
    # sqrt variants: on heavy-tailed data g(x)=x badly handicaps STAR -- with
    # sqrt its info rate on SparsePois is -0.972 against -1.727 for identity,
    # better than both Poisson (-1.113) and MedPois (-1.042). STAR must be judged
    # on its best transformation or the comparison is a strawman.
    elseif mname == "starnn_slice_sqrt"; return STARMFNN(N, M, K, ac, ac, 0.01, 1.0, 1.0, sqrt, x -> x^2, :slice)
    elseif mname == "starnn_mh_sqrt";    return STARMFNN(N, M, K, ac, ac, 0.01, 1.0, 1.0, sqrt, x -> x^2, :mh)
    elseif mname == "star_g";   return STARMFG(N, M, K, 1.0, 1.0, identity, identity)   # a,c do not apply
    else error("unknown model $mname") end
end

function run_one(ds, mname, ac, seed; NS=5000, NB=5000, NC=4, outdir=joinpath(SWEEP, "results_b"))
    yfile, ufile, perseed = datafiles(ds, seed)
    Y = readm(yfile); N, M = size(Y); K = 3
    raw = readm(ufile)
    Utrue = size(raw, 1) == N ? Float64.(raw) : Float64.(permutedims(raw))
    data = Dict("Y_NM" => Y)
    model = build(mname, ac, N, M, K)
    Random.seed!(seed)
    mask = rand(N, M) .< 0.2
    heldout = [(i, j) for i in 1:N for j in 1:M if mask[i, j]]

    samples = []
    t = @elapsed for ch in 1:NC
        s = fit(model, copy(data); nsamples=NS, nburnin=NB, nthin=1, mask=mask,
                initseed=seed * 1000 + ch, verbose=false)
        push!(samples, s)
    end

    mu = Array{Float64}(undef, NS, NC, N * M)
    ll = Array{Float64}(undef, NS, NC)
    acc = Float64[]
    for ch in 1:NC, s in 1:NS
        st = samples[ch][s]
        mu[s, ch, :] = vec(st["U_NK"] * st["V_KM"])
        ll[s, ch] = mean(evalulateLogLikelihood(model, st, data, nothing, i, j) for (i, j) in heldout)
        haskey(st, "accU") && !isnan(st["accU"]) && push!(acc, st["accU"])
    end
    essb = [MCD.ess(@view(mu[:, :, p]); kind=:bulk) for p in 1:(N * M)]
    esst = [MCD.ess(@view(mu[:, :, p]); kind=:tail) for p in 1:(N * M)]
    rh   = [MCD.rhat(@view(mu[:, :, p]); kind=:rank) for p in 1:(N * M)]
    # The MAX over 400 entries is an extreme order statistic dominated by a few
    # near-zero cells, and it is not comparable across matrix sizes. Recording the
    # median and 95th percentile too: on sparse data at a = 0.05 Poisson's max
    # reaches 1.038 while its median is 1.001 and NO entry exceeds 1.05, whereas
    # STAR-NN's median is itself 1.093 with 71% of entries failing -- one is a tail,
    # the other is a real failure, and max alone cannot tell them apart.
    ir = evaluateInfoRate(model, data, vcat(samples...), mask=mask, verbose=false)

    bp(Ut, U) = (S = abs.(cor(Ut, U)); best = -Inf; p0 = collect(1:K);
                 for p in permutations(1:K); sc = sum(S[k, p[k]] for k in 1:K); sc > best && (best = sc; p0 = collect(p)); end; p0)
    # posterior mean loadings, then permutation-aligned to the truth. Cosine is a
    # secondary metric here (ESS/s is the headline), so no per-draw label-switch
    # alignment is applied -- see cluster/recompute_cosine.jl for the careful version.
    allst = vcat(samples...)
    Um = zeros(N, K); for st in allst; Um .+= st["U_NK"]; end; Um ./= length(allst)
    Um = Um[:, bp(Utrue, Um)]
    cosine = mean(abs(dot(Utrue[:, k], Um[:, k])) / (norm(Utrue[:, k]) * norm(Um[:, k])) for k in 1:K)

    row = DataFrame(dataset=ds, model=mname, ac=ac, seed=seed,
                    inforate=ir, essmu_bulk=median(essb), essmu_tail=median(esst),
                    rhat_max=maximum(rh), rhat_med=median(rh),
                    rhat_q95=quantile(rh, 0.95), rhat_frac_bad=mean(rh .> 1.05),
                    essll_bulk=MCD.ess(ll; kind=:bulk),
                    cosine=cosine, time_s=t, ess_per_s=median(essb) / t,
                    accept=isempty(acc) ? NaN : mean(acc), iters=NC * (NS + NB))
    mkpath(outdir)
    CSV.write(joinpath(outdir, "$(ds)_$(mname)_$(ac)_$(seed).csv"), row)
    @printf("done %s%s %s a=c=%.2f seed %d: ir %.4f essmu %.0f ess/s %.1f cos %.3f acc %.2f (%.0fs)\n",
            ds, perseed ? "" : "[fixed]", mname, ac, seed, ir, median(essb), median(essb) / t, cosine,
            isempty(acc) ? NaN : mean(acc), t)

end
