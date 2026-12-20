# One cell of the Appendix D.3 experiment: (dataset, model, a = c, seed).
#   dataset: SparseCMP | CMP
#   model:   poisson | medpois | starnn_slice | starnn_mh | star_g

include("../../../../models/factormodels/PoissonMF.jl")
include("../../../../models/factormodels/OrderStatisticPoissonMF.jl")
include("../../../../models/factormodels/STARMFG.jl")
include("../../../../models/factormodels/STARMFNN.jl")
include("../../../../helper/mcmc_stuff.jl")
import MCMCDiagnosticTools as MCD      # qualified: mcmc_stuff.jl defines its own `ess`
using CSV, DataFrames, Random, Statistics, LinearAlgebra, Printf, Combinatorics

const HERE = @__DIR__
# Grid output lives under output/, with every other run output. SWEEPDIR overrides.
const SWEEP = get(ENV, "SWEEPDIR",
    abspath(joinpath(@__DIR__, "..", "..", "..", "..", "output", "synthetic", "factor_model", "sparse_priors")))

DATA = Dict(
  "SparseCMP" => (joinpath(SWEEP, "data/SparseCMPfactor.csv"), joinpath(SWEEP, "data/SparseCMPU_NK.csv")),
  "SparsePois"=> (joinpath(SWEEP, "data/SparsePoisfactor.csv"), joinpath(SWEEP, "data/SparsePoisU_NK.csv")),
  "SparseHi"  => (joinpath(SWEEP, "data/SparseHifactor.csv"), joinpath(SWEEP, "data/SparseHiU_NK.csv")))

readm(f) = Matrix(CSV.read(f, DataFrame))[1:end, 2:end]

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
    ir = evaluateInfoRate(model, data, vcat(samples...), mask=mask, verbose=false)

    bp(Ut, U) = (S = abs.(cor(Ut, U)); best = -Inf; p0 = collect(1:K);
                 for p in permutations(1:K); sc = sum(S[k, p[k]] for k in 1:K); sc > best && (best = sc; p0 = collect(p)); end; p0)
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
