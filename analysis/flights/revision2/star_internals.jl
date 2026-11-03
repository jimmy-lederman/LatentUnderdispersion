# Is STAR's remaining 5 ms tight, or is there fat left? Fairness cuts both ways:
# if we tune our model and not theirs, the published comparison is not credible.
using CSV, DataFrames, Random, Statistics, Printf, Distributions
ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(ROOT, "models/flights/flights_STAR.jl"))
df = select(CSV.read(joinpath(ROOT,"data/flights/flights_final.csv"), DataFrame), Not(1))
Y_NM = convert(Matrix{Int}, Matrix(select(df,1)))
I_N3 = convert(Matrix{Int}, Matrix(select(df,3:4)))
key = I_N3[:,1].*1000 .+ I_N3[:,2]; uk=unique(key); R=length(uk); N=length(key)
pos=Dict(k=>i for (i,k) in enumerate(uk)); routes_N=[pos[key[n]] for n in 1:N]
route_idx=[findall(routes_N .== r) for r in 1:R]; route_n=[length(route_idx[r]) for r in 1:R]
model = flights_STAR(N,1,R,1,1,50^2,sqrt,x->x^2)
data = Dict{String,Any}("Y_NM"=>copy(Y_NM),"route_idx"=>route_idx,"route_n"=>route_n,"routes_N"=>routes_N)

function state_after(k)
    Random.seed!(3); s = sample_prior(model)
    for _ in 1:k; ~, s = backward_sample(model, data, s, nothing); end
    s
end
function fulltime()
    st = state_after(10)
    ts = Float64[]
    for _ in 1:9
        push!(ts, @elapsed ((~, st) = backward_sample(model, data, st, nothing)))
    end
    median(ts), st
end
full, s = fulltime()
U_R = s["U_R"]; sig = s["sigma2_R"]

# isolate the two blocks -- everything passed as arguments so nothing reads a global
function zloop(Z::Vector{Float64}, U_R, sig, Y, rn, N::Int, g::F, g0::Float64) where F
    @inbounds for n in 1:N
        r = rn[n]; mu = U_R[r]; sd = sqrt(sig[r]); y = Y[n,1]
        Z[n] = y == 0 ? rand(Truncated(Normal(mu,sd), -Inf, g0)) :
                        rand(Truncated(Normal(mu,sd), g(y-1), g(y)))
    end
    Z
end
function routeloop(Z, U_R, sig, ridx, rn_, R::Int, tau2::Float64, a::Float64, b::Float64)
    acc = 0.0
    @inbounds for r in 1:R
        idx = ridx[r]; n = rn_[r]; s2 = sig[r]
        ss = 0.0; for i in idx; ss += Z[i]; end
        V = 1/(n/s2 + 1/tau2); m = V*(ss/s2)
        u = rand(Normal(m, sqrt(V)))
        q = 0.0; for i in idx; d = Z[i]-u; q += d*d; end
        acc += rand(InverseGamma(a + n/2, b + q/2))
    end
    acc
end
Zbuf = zeros(N)
zloop(Zbuf, U_R, sig, Y_NM, routes_N, N, sqrt, sqrt(0.0))
routeloop(Zbuf, U_R, sig, route_idx, route_n, R, 2500.0, 1.0, 1.0)
tz = median([@elapsed zloop(Zbuf, U_R, sig, Y_NM, routes_N, N, sqrt, sqrt(0.0)) for _ in 1:9])
tr = median([@elapsed routeloop(Zbuf, U_R, sig, route_idx, route_n, R, 2500.0, 1.0, 1.0) for _ in 1:9])
@printf("STAR full iteration      : %6.2f ms\n", 1e3full)
@printf("  truncated-normal loop  : %6.2f ms  (%.0f%%)\n", 1e3tz, 100tz/full)
@printf("  route loop (U, sigma2) : %6.2f ms  (%.0f%%)\n", 1e3tr, 100tr/full)
@printf("  unaccounted            : %6.2f ms  (%.0f%%)\n", 1e3(full-tz-tr), 100(full-tz-tr)/full)
@printf("\nper-observation cost: STAR %.0f ns/obs over N=%d\n", 1e9tz/N, N)
