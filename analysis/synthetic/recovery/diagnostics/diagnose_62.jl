# Section 6.2 (parameter recovery) -- baseline diagnostic.
#
# Question: do the two changes that fixed Section 6.3 / 7.1 also help here?
#   (a) hierarchical rate on the Gamma prior for the NB size r
#       (r ~ Gamma(a, b), b ~ Gamma(e0, f0) => b | r ~ Gamma(e0 + a, f0 + r),
#        the univariate case of `sample_rate_hyper` in helper/MatrixMF.jl)
#   (b) dropping the 250-iteration griddy initialization
#
# Section 6.2 uses the UNIVARIATE models, so the arithmetic is not the same as
# in 6.3. There the Gamma rate competes with D*log(1/p) ~ 7; here it competes
# with N*D*log(1/p) ~ 1700, so the hyperprior is expected to be inert. This
# script measures that rather than assuming it, and reports mixing either way
# so we can see where 6.2's real problems are.
#
# `fit` no longer accepts griddy/skipupdate/annealStrat, so chains are driven
# through backward_sample directly (same pattern as perf_review/test_*.jl).
#
# Usage:
#   julia --project=. revision2_experiments/param_recovery/diagnose_62.jl [nkeep] [nburn] [nchains]

include("../../../../models/other_models/OrderStatisticPoissonUnivariatePrior.jl")
include("../../../../models/other_models/OrderStatisticNegBinUnivariate1.jl")
include("../../../../revison_experiments/mcmc_stuff.jl")
using Random, Statistics, Printf

const NKEEP   = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 4000
const NBURN   = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 2000
const NCHAINS = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 4

const MU   = 50.0     # data-generating MEAN (both families)
const N    = 500
const DATASEED = 20250809

# rebuild a model with a new Gamma rate b (both structs carry a, b in slots 3,4)
newb(m::OrderStatisticNegBinUnivariate, b) =
    OrderStatisticNegBinUnivariate(m.N, m.M, m.a, b, m.alpha, m.beta, m.D, m.j)
newb(m::OrderStatisticPoissonUnivariatePrior, b) =
    OrderStatisticPoissonUnivariatePrior(m.N, m.M, m.a, b, m.Dmax, m.type, m.alpha, m.beta)

rank_of(D, type) = type == 1 ? 1 : (type == 2 ? div(D, 2) + 1 : D)

"""
Run one chain. `hier` puts the conjugate hyperprior on the Gamma rate b;
`griddy_init` prepends 250 griddy sweeps (the current Section 6.2 setting for NB).
Returns a (NKEEP, nqty) matrix of monitored quantities.
"""
function chain(model0, data, seed; hier, griddy_init, monitor)
    Random.seed!(seed)
    model = model0
    st = sample_prior(model)
    out = zeros(NKEEP, length(monitor(st)))
    isnb = model0 isa OrderStatisticNegBinUnivariate
    for s in 1:(NBURN + NKEEP)
        g = griddy_init && s <= 250
        ~, st = backward_sample(model, data, st; (isnb ? (; griddy=g) : (;))...)
        if hier
            # univariate case of sample_rate_hyper: V = [r], c = a
            model = newb(model, sample_rate_hyper([st["mu"]], model0.a))
        end
        if s > NBURN
            out[s - NBURN, :] .= monitor(st)
        end
    end
    return out
end

"""Run NCHAINS chains and return (chain_mat, elapsed) with chain_mat (iters, nqty, nchains)."""
function runchains(model0, data; hier, griddy_init, monitor, seed0)
    nq = length(monitor(sample_prior(model0)))
    cm = zeros(NKEEP, nq, NCHAINS)
    t = @elapsed for c in 1:NCHAINS
        cm[:, :, c] = chain(model0, data, seed0 + 977c; hier=hier,
                            griddy_init=griddy_init, monitor=monitor)
    end
    return cm, t
end

report(cm, q) = (mean(cm[:, q, :]),
                 quantile(vec(cm[:, q, :]), 0.025),
                 quantile(vec(cm[:, q, :]), 0.975))

# ---------------------------------------------------------------- NB family
# Y ~ OrderStat(NegBin(r, p), D, j) with r = MU*p/(1-p) so the parent mean is MU.
# Monitored: parent mean r(1-p)/p (target MU) and p (target ptrue) -- exactly the
# two functionals the Section 6.2 figures plot.
println("="^96)
println("NB order statistic, D = 5, N = $N, parent mean $MU, $NCHAINS chains, ",
        "$NBURN burn-in + $NKEEP kept")
println("="^96)
@printf("%-6s %-5s %-16s %22s %8s %8s %22s %8s %8s %7s\n",
        "type", "p*", "setting", "mean (95%)", "Rhat", "ESS", "p (95%)", "Rhat", "ESS", "sec")

nbmon(st) = [st["mu"] * (1 - st["p"]) / st["p"], st["p"]]

for type in [1, 2, 3], ptrue in [0.25, 0.5, 0.75]
    D = 5; j = rank_of(D, type)
    rtrue = MU * ptrue / (1 - ptrue)
    Random.seed!(DATASEED + 13type + round(Int, 100ptrue))
    Y = rand(OrderStatistic(NegativeBinomial(rtrue, ptrue), D, j), N)
    data = Dict("Y_NM" => reshape(Y, :, 1))
    m0 = OrderStatisticNegBinUnivariate(N, 1, 1.0, 0.01, 1.0, 1.0, D, j)

    for (label, hier, gi) in [("griddy250, fixed b", false, true),   # current 6.2
                              ("griddy250, hier b",  true,  true),
                              ("no griddy, fixed b", false, false),
                              ("no griddy, hier b",  true,  false)]
        cm, t = runchains(m0, data; hier=hier, griddy_init=gi, monitor=nbmon,
                          seed0=DATASEED + type)
        rh = rhat_split_multivariate(cm); es = ess_multichain(cm)
        mm, ml, mu_ = report(cm, 1); pm, pl, pu = report(cm, 2)
        @printf("%-6d %-5.2f %-16s %7.2f [%6.2f,%6.2f] %8.3f %8.0f %7.3f [%6.3f,%6.3f] %8.3f %8.0f %7.0f\n",
                type, ptrue, label, mm, ml, mu_, rh[1], es[1], pm, pl, pu, rh[2], es[2], t)
        flush(stdout)
    end
    println()
end

# ------------------------------------------------------------ Poisson family
# Y ~ OrderStat(Poisson(mu), D, j), D unknown with a Binomial(Dmax-1, p) prior.
# The Gamma rate here is the rate on the Poisson mean, which the data pin
# directly, so the hyperprior should be inert -- checked for consistency.
println("="^96)
println("Poisson order statistic, Dmax = 15, N = $N, mu = $MU, $NCHAINS chains, ",
        "$NBURN burn-in + $NKEEP kept")
println("="^96)
@printf("%-6s %-4s %-10s %22s %8s %8s %20s %8s %7s\n",
        "type", "D*", "setting", "mu (95%)", "Rhat", "ESS", "D (95%)", "Rhat", "sec")

poismon(st) = [st["mu"], Float64(st["D"])]

for type in [1, 2, 3], D in [1, 5, 9]
    j = rank_of(D, type)
    Random.seed!(DATASEED + 7type + D)
    Y = rand(OrderStatistic(Poisson(MU), D, j), N)
    data = Dict("Y_NM" => reshape(Y, :, 1))
    m0 = OrderStatisticPoissonUnivariatePrior(N, 1, 1.0, 0.01, 15, type, 1.0, 1.0)

    for (label, hier) in [("fixed b", false), ("hier b", true)]
        cm, t = runchains(m0, data; hier=hier, griddy_init=false, monitor=poismon,
                          seed0=DATASEED + type + 31D)
        rh = rhat_split_multivariate(cm); es = ess_multichain(cm)
        mm, ml, mu_ = report(cm, 1); dm, dl, du = report(cm, 2)
        @printf("%-6d %-4d %-10s %7.2f [%6.2f,%6.2f] %8.3f %8.0f %5.2f [%5.1f,%5.1f] %8.3f %7.0f\n",
                type, D, label, mm, ml, mu_, rh[1], es[1], dm, dl, du, rh[2], t)
        flush(stdout)
    end
    println()
end
