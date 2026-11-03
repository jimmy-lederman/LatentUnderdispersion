# Validation for the Section 7.1 flights speedups.
#  A. new D-update logprobs vs the OLD implementation, on the real data, over many mu
#     (finite cases must agree to rounding; the old -Inf cases must become finite&correct)
#  B. full backward_sample: old vs new chains, same seed
#  C. timing, interleaved
using CSV, DataFrames, Random, Statistics, Printf, Distributions

ROOT = joinpath(@__DIR__, "..", "..", "..")
include(joinpath(ROOT, "models/flights/flights.jl"))

df = select(CSV.read(joinpath(ROOT, "data/flights/flights_final.csv"), DataFrame), Not(1))
Y_NM = convert(Matrix{Int}, Matrix(select(df, 1)))
I_N3 = convert(Matrix{Int}, Matrix(select(df, 3:4)))
key = I_N3[:,1] .* 1000 .+ I_N3[:,2]
uk = unique(key); R = length(uk); N = length(key)
pos = Dict(k => i for (i,k) in enumerate(uk))
routes_N = [pos[key[n]] for n in 1:N]
route_idx = [findall(routes_N .== r) for r in 1:R]
route_n   = [length(route_idx[r]) for r in 1:R]
Dmax = 9
model = flights(N, 1, R, Dmax, 1.0, 0.01, 1.0, 1.0)
data = Dict{String,Any}("Y_NM"=>Y_NM, "route_idx"=>route_idx, "route_n"=>route_n, "routes_N"=>routes_N)

logbinom(n,k) = lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1)
prior(p) = [logbinom(Int((Dmax-1)÷2), Int((d-1)÷2)) + (d-1)*log(p)/2 + (Dmax-d)*log(1-p)/2 for d in 1:2:Dmax]

# --- OLD D-update scoring, verbatim from git HEAD ---
function old_logprobs(mu, Ys, lp_prior)
    logprobs = copy(lp_prior)
    for d in 1:2:Dmax
        j = (d ÷ 2) + 1
        dist = d == 1 ? Poisson(mu) : OrderStatistic(Poisson(mu), d, j)
        logprobs[j] += sum(logpdf.(dist, Ys))
    end
    logprobs
end
# --- NEW D-update scoring, mirroring flights.jl ---
uY, cY = route_ycounts(Y_NM, route_idx)
cand = collect(1:2:Dmax); ncand = length(cand)
tabs = [orderstat_grid_coefs(d, (d÷2)+1) for d in cand]
function new_logprobs(mu, r, lp_prior)
    logprobs = copy(lp_prior)
    dist = Poisson(mu)
    pA = Vector{Float64}(undef, Dmax+1); pE = similar(pA); pB = similar(pA)
    for i in eachindex(uY[r])
        y = uY[r][i]; c = cY[r][i]
        F = cdf(dist,y); f = pdf(dist,y); lf = logpdf(dist,y)
        for ci in 1:ncand
            d = cand[ci]
            if d == 1
                logprobs[ci] += c*lf
            else
                j = (d÷2)+1
                v = logpmf_orderstat_grid(F,f,d,j,tabs[ci],pA,pE,pB)
                isnan(v) && (v = logpmfOrderStatPoisson(y,mu,d,j))
                logprobs[ci] += c*v
            end
        end
    end
    logprobs
end

println("="^72)
println("A. D-update logprobs: new vs old, all $R routes x 3 mu multipliers")
lp = prior(0.5)
maxreldiff = 0.0; nfixed = 0; nfinite = 0; worstroute = 0
for r in 1:R, m in (0.8, 1.0, 1.25)
    Ys = Y_NM[route_idx[r], 1]
    isempty(Ys) && continue
    mu = mean(Ys) * m
    o = old_logprobs(mu, Ys, lp); n = new_logprobs(mu, r, lp)
    for ci in 1:ncand
        if isfinite(o[ci])
            global nfinite += 1
            rd = abs(n[ci]-o[ci]) / max(abs(o[ci]), 1.0)
            if rd > maxreldiff; global maxreldiff = rd; global worstroute = r; end
        else
            global nfixed += isfinite(n[ci]) ? 1 : 0
        end
    end
end
@printf("   finite candidates compared : %d\n", nfinite)
@printf("   max relative difference    : %.3e   (worst route %d)\n", maxreldiff, worstroute)
@printf("   old -Inf now finite        : %d\n", nfixed)

println("\nB. full backward_sample, old-vs-new is not bitwise (different pmf path);")
println("   instead: 200 sweeps, check the sampler runs clean and D posterior is sane")
Random.seed!(11)
state = sample_prior(model)
for s in 1:200
    global state
    ~, state = backward_sample(model, data, state, nothing)
end
D_R = state["D_R"]
@printf("   D distribution after 200 sweeps: ")
for d in 1:2:Dmax; @printf("D=%d:%d  ", d, count(==(d), D_R)); end
println()
@printf("   mean D = %.3f   p = %.3f   mu range = [%.1f, %.1f]\n",
        mean(D_R), state["p"], minimum(state["U_R"]), maximum(state["U_R"]))
@printf("   all mu finite & positive: %s\n", all(isfinite, state["U_R"]) && all(>(0), state["U_R"]))

println("\nC. timing, interleaved (full D-update scoring over all routes)")
mus = [route_n[r] > 0 ? mean(Y_NM[route_idx[r],1]) : 100.0 for r in 1:R]
runold() = (s=0.0; for r in 1:R; ys=Y_NM[route_idx[r],1]; isempty(ys) || (s+=old_logprobs(mus[r],ys,lp)[1]); end; s)
runnew() = (s=0.0; for r in 1:R; s += new_logprobs(mus[r],r,lp)[1]; end; s)
runold(); runnew()
told = Float64[]; tnew = Float64[]
for rep in 1:5
    push!(told, @elapsed runold())
    push!(tnew, @elapsed runnew())
end
@printf("   old %.1f ms   new %.1f ms   speedup %.1fx  (medians of 5, interleaved)\n",
        1e3*median(told), 1e3*median(tnew), median(told)/median(tnew))
println("="^72)
