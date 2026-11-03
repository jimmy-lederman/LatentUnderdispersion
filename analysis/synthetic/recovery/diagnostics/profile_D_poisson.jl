# Is the Poisson order-statistic D failure in Section 6.2 a MIXING problem or a
# posterior feature?
#
# diagnose_62.jl shows the (mu, D) chain freezing: e.g. type 1 (min), true D = 1,
# the chain sits at D = 2, mu = 54.5 forever, and type 1 / type 3 at D = 5 give
# R-hat > 10. With N = 500 both full conditionals are near-degenerate -- D | mu is
# a Gumbel-max over a sum of 500 log-pmfs, mu | D a Gamma with shape ~ 500*D*mu --
# so one-at-a-time Gibbs is effectively a deterministic map and can park on a
# non-modal (D, mu) pair.
#
# This script maximizes the log-likelihood over mu for each candidate D (profile
# likelihood) on the SAME datasets. If the true D wins the profile, the sampler is
# at fault and a joint (D, mu) update fixes it. If a wrong D wins, the data really
# do not identify D and no sampler change will help.
#
# Usage: julia --project=. revision2_experiments/param_recovery/profile_D_poisson.jl

include("../../../../models/other_models/OrderStatisticPoissonUnivariatePrior.jl")
using Random, Statistics, Printf

const MU = 50.0
const N = 500
const DATASEED = 20250809
const DMAX = 15

rank_of(D, type) = type == 1 ? 1 : (type == 2 ? div(D, 2) + 1 : D)

loglik(Y, mu, D, j) = sum(logpmfOrderStatPoisson(y, mu, D, j) for y in Y)

"golden-section maximization of mu -> loglik on [lo, hi]"
function profile_mu(Y, D, j; lo=1.0, hi=400.0, tol=1e-6)
    invphi = (sqrt(5) - 1) / 2
    a, b = lo, hi
    c = b - invphi * (b - a); d = a + invphi * (b - a)
    fc = loglik(Y, c, D, j); fd = loglik(Y, d, D, j)
    while b - a > tol
        if fc > fd
            b, d, fd = d, c, fc
            c = b - invphi * (b - a); fc = loglik(Y, c, D, j)
        else
            a, c, fc = c, d, fd
            d = a + invphi * (b - a); fd = loglik(Y, d, D, j)
        end
    end
    mustar = (a + b) / 2
    return mustar, loglik(Y, mustar, D, j)
end

println("Profile log-likelihood over D (mu maximized out), N = $N, true mu = $MU")
println("A '*' marks the profile-maximizing D; 'true' marks the data-generating D.\n")

for type in [1, 2, 3], Dtrue in [1, 5, 9]
    jt = rank_of(Dtrue, type)
    Random.seed!(DATASEED + 7type + Dtrue)
    Y = rand(OrderStatistic(Poisson(MU), Dtrue, jt), N)

    Ds = type == 2 ? collect(1:2:DMAX) : collect(1:DMAX)
    res = [(D, profile_mu(Y, D, rank_of(D, type))...) for D in Ds]
    best = argmax(x -> x[3], res)

    @printf("type %d, true D = %-2d (mean %.1f, var %.1f)\n", type, Dtrue, mean(Y), var(Y))
    for (D, mus, ll) in res
        tag = (D == best[1] ? "*" : " ") * (D == Dtrue ? " true" : "     ")
        @printf("   D=%-3d mu_hat=%7.2f  loglik=%12.2f  delta=%9.2f  %s\n",
                D, mus, ll, ll - best[3], tag)
    end
    println()
end
