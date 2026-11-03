# Why does STAR beat MedPoisson on the flights held-out predictive density?
#
# Hypothesis: MedPois(mu, D) can only realise a DISCRETE ladder of dispersion levels
# (one per odd D), because D is the only knob controlling dispersion once mu is fixed by
# the mean. STAR carries a free continuous sigma2_k per route on top of mu_k, so it can
# match any dispersion. Routes whose empirical dispersion falls BETWEEN two rungs of the
# MedPois ladder should therefore be where STAR gains, and routes sitting near a rung
# should be where the two tie.
#
# Uses the per-cell held-out log predictive density saved by runflights_heldout.jl, so no
# refitting is needed.
using JLD, Statistics, Printf, LogExpFunctions, CSV, DataFrames, Distributions, Random

const ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
const DIR  = joinpath(ROOT, "output/flights/revisionsamples")
const MASKS = [101, 102, 103, 104, 105]

fname(t, D, g, m, c) = t == 1 ? "MedPoissonD$(D)mask$(m)chain$(c).jld" :
                       t == 2 ? "STARg$(g)mask$(m)chain$(c).jld" :
                       t == 3 ? "MedPoissonFlatD$(D)mask$(m)chain$(c).jld" :
                                "STARFlatg$(g)mask$(m)chain$(c).jld"

# per-cell log posterior-mean predictive density, chains pooled exactly
function percell(t, D, g, m)
    pc = [load(joinpath(DIR, fname(t, D, g, m, c)))["heldout_logmeanexp_cells"] for c in 1:4]
    [logsumexp([pc[i][h] for i in 1:4]) - log(4) for h in eachindex(pc[1])]
end
heldrows(t, D, g, m) = load(joinpath(DIR, fname(t, D, g, m, 1)))["heldout_rows"]

# ---- route structure, rebuilt exactly as the run script does ----
df = select(CSV.read(joinpath(ROOT, "data/flights/flights_final.csv"), DataFrame), Not(1))
Y = convert(Matrix{Int}, Matrix(select(df, 1)))[:, 1]
I = convert(Matrix{Int}, Matrix(select(df, 3:4)))
key = I[:, 1] .* 1000 .+ I[:, 2]
uk = unique(key); R = length(uk)
pos = Dict(k => i for (i, k) in enumerate(uk))
routes_N = [pos[key[n]] for n in 1:length(key)]
route_rows = [findall(==(r), routes_N) for r in 1:R]
route_disp = [length(route_rows[r]) > 3 ? var(Y[route_rows[r]]) / mean(Y[route_rows[r]]) : NaN
              for r in 1:R]
route_n = [length(route_rows[r]) for r in 1:R]

# ---- the dispersion ladder MedPois can actually reach ----
# Var/Mean of the median of D iid Poisson(mu), at a mu typical of this data.
function medpois_disp(mu, D; n = 400_000, seed = 1)
    Random.seed!(seed)
    j = div(D, 2) + 1
    x = rand(OrderStatistic(Poisson(mu), D, j), n)
    var(x) / mean(x)
end

println("="^92)
println("1. THE DISPERSION LADDER  (Var/Mean achievable by MedPois at mu = 136, the data mean)")
ladder = [(D, medpois_disp(136.0, D)) for D in 1:2:9]
for (D, d) in ladder
    @printf("   D = %d  ->  dispersion %.3f\n", D, d)
end
emp = filter(!isnan, route_disp)
@printf("\n   empirical within-route dispersion: median %.3f, IQR [%.3f, %.3f]\n",
        median(emp), quantile(emp, .25), quantile(emp, .75))
gaps = count(d -> ladder[2][2] < d < ladder[1][2], emp)
@printf("   routes falling BETWEEN the D=3 and D=1 rungs (%.2f, %.2f): %d / %d (%.0f%%)\n",
        ladder[2][2], ladder[1][2], gaps, length(emp), 100gaps / length(emp))

# ---- per-route advantage of STAR over MedPois ----
println("\n" * "="^92)
println("2. WHERE DOES STAR'S ADVANTAGE COME FROM?  (per held-out flight, STAR - MedPois)")
diff_by_route = [Float64[] for _ in 1:R]
alldiff = Float64[]
for m in MASKS
    rows = heldrows(1, 0, 0, m)
    @assert rows == heldrows(2, 0, 2, m)
    d = percell(2, 0, 2, m) .- percell(1, 0, 0, m)
    append!(alldiff, d)
    for (h, row) in enumerate(rows)
        push!(diff_by_route[routes_N[row]], d[h])
    end
end
@printf("   mean advantage per held-out flight: %+.5f nats  (over %d flights)\n",
        mean(alldiff), length(alldiff))
@printf("   share of individual flights where STAR is better: %.1f%%\n",
        100mean(alldiff .> 0))

rmean = [isempty(diff_by_route[r]) ? NaN : mean(diff_by_route[r]) for r in 1:R]
ok = findall(r -> !isnan(rmean[r]) && !isnan(route_disp[r]), 1:R)
@printf("   routes where STAR is better: %d / %d\n", count(r -> rmean[r] > 0, ok), length(ok))

# concentration: is the gap a few routes or broad?
w = [length(diff_by_route[r]) * rmean[r] for r in ok]        # total nats contributed
ordv = sort(w, rev = true)
tot = sum(ordv)
@printf("   top 10%% of routes account for %.0f%% of STAR's total advantage\n",
        100 * sum(ordv[1:max(1, length(ordv) ÷ 10)]) / tot)

println("\n" * "="^92)
println("3. ADVANTAGE vs WHERE THE ROUTE SITS ON THE LADDER")
println("   (binned by empirical within-route dispersion; rungs marked)")
edges = [0.0, 0.35, 0.5, 0.62, 0.75, 0.9, 1.1, 1.5, Inf]
@printf("   %-16s %7s %10s %12s\n", "dispersion bin", "routes", "STAR-MedP", "% routes won")
for i in 1:length(edges)-1
    sel = [r for r in ok if edges[i] <= route_disp[r] < edges[i+1]]
    isempty(sel) && continue
    @printf("   [%.2f, %-6.2f) %7d %10.4f %11.0f%%\n", edges[i], edges[i+1], length(sel),
            mean(rmean[sel]), 100mean(rmean[sel] .> 0))
end
@printf("\n   rungs: D=9 %.2f | D=7 %.2f | D=5 %.2f | D=3 %.2f | D=1 %.2f\n",
        ladder[5][2], ladder[4][2], ladder[3][2], ladder[2][2], ladder[1][2])
println("="^92)
