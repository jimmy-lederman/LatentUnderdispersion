# How much of OUR Z-step is per-observation setup that duplicate (route, Y) pairs share?
# Everything passed as arguments -- no globals in any timed loop.
using CSV, DataFrames, Random, Statistics, Printf, Distributions
ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(ROOT, "models/flights/flights.jl"))
df = select(CSV.read(joinpath(ROOT,"data/flights/flights_final.csv"), DataFrame), Not(1))
Y_NM = convert(Matrix{Int}, Matrix(select(df,1)))
I_N3 = convert(Matrix{Int}, Matrix(select(df,3:4)))
key = I_N3[:,1].*1000 .+ I_N3[:,2]; uk=unique(key); R=length(uk); N=length(key)
pos=Dict(k=>i for (i,k) in enumerate(uk)); routes_N=[pos[key[n]] for n in 1:N]
route_idx=[findall(routes_N .== r) for r in 1:R]; route_n=[length(route_idx[r]) for r in 1:R]
model = flights(N,1,R,9,1.0,0.01,1.0,1.0)
data = Dict{String,Any}("Y_NM"=>Y_NM,"route_idx"=>route_idx,"route_n"=>route_n,"routes_N"=>routes_N)

function burn(k)
    Random.seed!(7); s = sample_prior(model)
    for _ in 1:k; ~, s = backward_sample(model, data, s, nothing); end
    s
end
st = burn(8); mu = copy(st["U_R"]); D_R = Int.(st["D_R"])

# full Z-step as the model runs it
function zstep(mu, D_R, Y, rn, N::Int)
    tot = 0
    @inbounds for n in 1:N
        r = rn[n]; d = D_R[r]
        tot += sampleSumGivenOrderStatistic(Y[n,1], d, div(d,2)+1, Poisson(mu[r]))
    end
    tot
end
# just the shared parent-distribution setup, once per observation
function consts_per_obs(mu, Y, ridx, R::Int)
    acc = 0.0
    @inbounds for r in 1:R
        dist = Poisson(mu[r])
        for n in ridx[r]; acc += os_consts(dist, Y[n,1]).pdfY; end
    end
    acc
end
# the same setup, once per distinct Y on the route
function consts_per_distinct(mu, uY, R::Int)
    acc = 0.0
    @inbounds for r in 1:R
        dist = Poisson(mu[r])
        for y in uY[r]; acc += os_consts(dist, y).pdfY; end
    end
    acc
end
uY, cY = route_ycounts(Y_NM, route_idx)
zstep(mu,D_R,Y_NM,routes_N,N); consts_per_obs(mu,Y_NM,route_idx,R); consts_per_distinct(mu,uY,R)
tz = median([@elapsed zstep(mu,D_R,Y_NM,routes_N,N) for _ in 1:7])
tc = median([@elapsed consts_per_obs(mu,Y_NM,route_idx,R) for _ in 1:7])
ta = median([@elapsed consts_per_distinct(mu,uY,R) for _ in 1:7])
@printf("mean D = %.2f   observations = %d   distinct (route,Y) = %d  (%.2fx redundancy)\n",
        mean(D_R), N, sum(length,uY), N/sum(length,uY))
@printf("Z-step (sampleSumGivenOrderStatistic over all N) : %6.2f ms  = %.0f ns/obs\n", 1e3tz, 1e9tz/N)
@printf("  os_consts once per observation                 : %6.2f ms  (%.0f%% of Z-step)\n", 1e3tc, 100tc/tz)
@printf("  os_consts once per distinct (route,Y)          : %6.2f ms\n", 1e3ta)
@printf("  => saving available from aggregation           : %6.2f ms  -> Z-step %.2f ms (%.2fx)\n",
        1e3(tc-ta), 1e3(tz-(tc-ta)), tz/(tz-(tc-ta)))
