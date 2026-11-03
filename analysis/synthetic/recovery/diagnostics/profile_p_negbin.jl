# Is the Section 6.2 negative-binomial p WEAKLY IDENTIFIED, or merely badly mixed?
#
# diagnose_62.jl finds ESS(p) ~ 15 out of 12,000 draws with R-hat up to 8, while
# the parent mean r(1-p)/p is fine. That is the r-p ridge, but it does not by
# itself say whether the posterior for p is genuinely flat at N = 500 or whether
# the sampler is just crawling along a ridge that the data do pin down.
#
# The distinction decides what can be reported:
#   - flat likelihood  -> no sampler can help; either report a functional that IS
#                         identified, or raise N until p is identified
#   - sharp likelihood -> the width is a sampling artefact and long enough chains
#                         (or a better kernel) will give tight, correct intervals
#
# This profiles the log-likelihood over p, maximizing r out at each p, and reports
# the 95% profile-likelihood interval (the set within 1.92 log units of the max).
# Run at the paper's N = 500 and at N = 5000 to see how fast identification
# improves with sample size.
#
# Usage: julia --project=. revision2_experiments/param_recovery/profile_p_negbin.jl

include("../../../../models/other_models/OrderStatisticNegBinUnivariate1.jl")
using Random, Statistics, Printf

const MU = 50.0                 # data-generating parent MEAN
const DATASEED = 20250809

# collapse to (value, multiplicity): the likelihood only sees the counts
function counts(Y)
    d = Dict{Int,Int}()
    for y in Y; yi = Int(y); d[yi] = get(d, yi, 0) + 1; end
    vs = sort!(collect(keys(d)))
    return vs, [d[v] for v in vs]
end

loglik(vs, cs, r, p, D, j) =
    sum(cs[i]*logpmfOrderStatNegBin(vs[i], r, p, D, j) for i in eachindex(vs))

"golden-section maximization over r at fixed p"
function profile_r(vs, cs, p, D, j; lo=0.5, hi=5000.0, tol=1e-4)
    invphi = (sqrt(5) - 1)/2
    a, b = lo, hi
    c = b - invphi*(b-a); d = a + invphi*(b-a)
    fc = loglik(vs, cs, c, p, D, j); fd = loglik(vs, cs, d, p, D, j)
    while b - a > tol
        if fc > fd
            b, d, fd = d, c, fc
            c = b - invphi*(b-a); fc = loglik(vs, cs, c, p, D, j)
        else
            a, c, fc = c, d, fd
            d = a + invphi*(b-a); fd = loglik(vs, cs, d, p, D, j)
        end
    end
    rs = (a+b)/2
    return rs, loglik(vs, cs, rs, p, D, j)
end

const PGRID = collect(0.02:0.005:0.98)

println("Profile log-likelihood over p (r maximized out), parent mean = $MU, D = 5.")
println("95% profile interval = {p : logLik(p) > max - 1.92}.")
println("A wide interval means the DATA cannot separate r from p; a narrow one")
println("means diagnose_62.jl's wide posteriors are a sampling artefact.\n")

@printf("%-5s %-6s %-7s %10s %10s %22s %9s\n",
        "N", "type", "p*", "p_hat", "mean_hat", "95% profile interval", "width")

for N in [500, 5000], type in [1, 2, 3], ptrue in [0.25, 0.5, 0.75]
    D = 5; j = type == 1 ? 1 : (type == 2 ? div(D,2)+1 : D)
    rtrue = MU*ptrue/(1-ptrue)
    Random.seed!(DATASEED + 13type + round(Int, 100ptrue))
    Y = rand(OrderStatistic(NegativeBinomial(rtrue, ptrue), D, j), N)
    vs, cs = counts(Y)

    prof = [profile_r(vs, cs, p, D, j) for p in PGRID]
    lls = [x[2] for x in prof]
    imax = argmax(lls)
    inset = findall(l -> l > lls[imax] - 1.92, lls)
    lo, hi = PGRID[minimum(inset)], PGRID[maximum(inset)]
    rhat = prof[imax][1]
    @printf("%-5d %-6d %-7.2f %10.3f %10.2f      [%.3f, %.3f]  %9.3f\n",
            N, type, ptrue, PGRID[imax], rhat*(1-PGRID[imax])/PGRID[imax], lo, hi, hi-lo)
    flush(stdout)
end
