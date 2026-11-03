# Does fixing D high and letting p carry the dispersion change the SHAPE of the fitted
# distribution, independently of getting the dispersion right?
#
# Controlled test: for each route and each fixed D, solve for (r, p) so that the
# median-of-D NB(r, p) matches that route's empirical MEAN and VARIANCE exactly. Moment
# matching removes "dispersion coverage" as an explanation -- every D that is feasible
# hits the same first two moments. Anything left is shape.
#
# Then compare, per D: the average log-likelihood of the route's own observations, and the
# skewness of the fitted distribution against the empirical skewness.
using CSV, DataFrames, Statistics, Printf, Distributions
ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(ROOT, "helper/OrderStatsSampling.jl"))

# pmf of the median of D iid NB(r,p), on a truncated support
function mednb_pmf(r, p, D)
    d = NegativeBinomial(r, p); j = div(D, 2) + 1
    lo = max(0, floor(Int, quantile(d, 1e-10)) - 2)
    hi = ceil(Int, quantile(d, 1 - 1e-10)) + 2
    ys = lo:hi
    w = D == 1 ? [pdf(d, y) for y in ys] :
                 [exp(logpmf_orderstat_grid_cached(cdf(d, y), pdf(d, y), D, j)) for y in ys]
    s = sum(w); s <= 0 && return (ys, fill(NaN, length(ys)))
    return (ys, w ./ s)
end
function moments(r, p, D)
    ys, w = mednb_pmf(r, p, D)
    any(isnan, w) && return (NaN, NaN, NaN)
    m = sum(w .* ys); v = sum(w .* (ys .- m) .^ 2)
    sk = sum(w .* (ys .- m) .^ 3) / v^1.5
    (m, v, sk)
end

# for fixed (p, D), mean is increasing in r -> bisect r to hit the target mean
function solve_r(target_m, p, D; lo = 1e-3, hi = 1e7)
    for _ in 1:200
        mid = sqrt(lo * hi)
        m, _, _ = moments(mid, p, D)
        isnan(m) && return NaN
        m < target_m ? (lo = mid) : (hi = mid)
        hi / lo < 1 + 1e-10 && break
    end
    sqrt(lo * hi)
end
# dispersion is decreasing in p -> bisect p to hit the target variance
function solve_rp(target_m, target_v, D)
    f(p) = (r = solve_r(target_m, p, D); isnan(r) && return NaN; (_, v, _) = moments(r, p, D); v - target_v)
    lo, hi = 1e-4, 1 - 1e-6
    flo, fhi = f(lo), f(hi)
    (isnan(flo) || isnan(fhi)) && return (NaN, NaN)
    flo * fhi > 0 && return (NaN, NaN)          # target variance unreachable at this D
    local p
    for _ in 1:80
        p = (lo + hi) / 2
        fm = f(p)
        isnan(fm) && return (NaN, NaN)
        (flo * fm <= 0) ? (hi = p; fhi = fm) : (lo = p; flo = fm)
    end
    p = (lo + hi) / 2
    (solve_r(target_m, p, D), p)
end

df = select(CSV.read(joinpath(ROOT, "data/flights/flights_final.csv"), DataFrame), Not(1))
Y = convert(Matrix{Int}, Matrix(select(df, 1)))[:, 1]
I = convert(Matrix{Int}, Matrix(select(df, 3:4)))
key = I[:, 1] .* 1000 .+ I[:, 2]; uk = unique(key)
idx = Dict(k => Int[] for k in uk); for n in eachindex(key); push!(idx[key[n]], n); end
sizes = [(length(idx[k]), k) for k in uk]
sort!(sizes, rev = true)
routes = [k for (n, k) in sizes[1:12]]        # the 12 largest routes: reliable moments

println("="^96)
println("MOMENT-MATCHED FIT BY FIXED D  (mean and variance matched exactly at every feasible D)")
println("avg log-likelihood of the route's own flights, and fitted vs empirical skewness\n")
@printf("%-6s %5s %7s %7s | %s\n", "route", "n", "mean", "disp", "avg loglik by D  (skew in parens)")
@printf("%-6s %5s %7s %7s | %-22s %-22s %-22s %-22s %-22s\n", "", "", "", "",
        "D=1", "D=3", "D=5", "D=7", "D=9")
Dlist = [1, 3, 5, 7, 9]
agg = Dict(D => Float64[] for D in Dlist)
for k in routes
    ys = Y[idx[k]]; n = length(ys)
    m = mean(ys); v = var(ys); sk_emp = sum((ys .- m) .^ 3) / n / std(ys)^3
    @printf("%-6d %5d %7.1f %7.3f | ", k, n, m, v / m)
    for D in Dlist
        r, p = solve_rp(m, v, D)
        if isnan(r)
            @printf("%-22s ", "infeasible")
            continue
        end
        yy, w = mednb_pmf(r, p, D)
        pmap = Dict(yy[i] => w[i] for i in eachindex(yy))
        ll = mean([log(max(get(pmap, y, 0.0), 1e-300)) for y in ys])
        _, _, sk = moments(r, p, D)
        push!(agg[D], ll)
        @printf("%7.4f (%+.2f)      ", ll, sk)
    end
    @printf("  [emp skew %+.2f]\n", sk_emp)
end
println()
@printf("%-28s", "mean avg-loglik over routes:")
for D in Dlist
    v = agg[D]
    @printf("  D=%d %s", D, isempty(v) ? "  --   " : @sprintf("%7.4f", mean(v)))
end
println("\n" * "="^96)
