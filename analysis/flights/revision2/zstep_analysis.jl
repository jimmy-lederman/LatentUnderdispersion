# Why is the Z-step now the bottleneck, and how far can it be pushed?
using CSV, DataFrames, Random, Statistics, Printf, Distributions
ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(ROOT, "models/flights/flights.jl"))
df = select(CSV.read(joinpath(ROOT,"data/flights/flights_final.csv"), DataFrame), Not(1))
Y_NM = convert(Matrix{Int}, Matrix(select(df,1)))
I_N3 = convert(Matrix{Int}, Matrix(select(df,3:4)))
key = I_N3[:,1].*1000 .+ I_N3[:,2]; uk=unique(key); R=length(uk); N=length(key)
pos=Dict(k=>i for (i,k) in enumerate(uk)); routes_N=[pos[key[n]] for n in 1:N]
route_idx=[findall(routes_N .== r) for r in 1:R]; route_n=[length(route_idx[r]) for r in 1:R]
Dmax=9
model = flights(N,1,R,Dmax,1.0,0.01,1.0,1.0)
data = Dict{String,Any}("Y_NM"=>Y_NM,"route_idx"=>route_idx,"route_n"=>route_n,"routes_N"=>routes_N)

function burnin(k)
    Random.seed!(7); s = sample_prior(model)
    for _ in 1:k; ~, s = backward_sample(model, data, s, nothing); end
    s
end
state = burnin(8)
mu_post = copy(state["U_R"]); D_post = copy(state["D_R"])

println("threads = $(Threads.nthreads()),  physical cores = 12")
println("\n1. Z-STEP COST vs THE D STATE  (D update skipped; Z + mu update only)")
println("   D state              mean D   ms/iter")
function ztime(Dvec)
    s = Dict("U_R"=>copy(mu_post), "D_R"=>copy(Dvec), "p"=>0.5)
    for _ in 1:2; ~, s = backward_sample(model, data, s, nothing, skipupdatealways=["D_R"]); end
    ts = [@elapsed ((~, s) = backward_sample(model, data, s, nothing, skipupdatealways=["D_R"])) for _ in 1:5]
    median(ts)
end
for (lab, Dv) in [("all D = 1", fill(1,R)), ("posterior D", D_post),
                  ("all D = 3", fill(3,R)), ("all D = 5", fill(5,R)), ("all D = 9", fill(9,R))]
    @printf("   %-18s   %5.2f   %6.1f\n", lab, mean(Dv), 1e3*ztime(Dv))
end
@printf("\n   posterior D breakdown: ")
for d in 1:2:Dmax; @printf("D=%d:%d  ", d, count(==(d), D_post)); end
println("\n   (D == 1 short-circuits sampleSumGivenOrderStatistic entirely -- it returns Y)")

println("\n2. HEADROOM FROM AGGREGATION: how much of the Z-step is per-observation setup?")
# os_consts is recomputed per observation, but only depends on (mu_route, Y) --
# there are far fewer distinct (route, Y) pairs than observations
ndistinct = sum(length(unique(Y_NM[route_idx[r],1])) for r in 1:R)
@printf("   observations                    : %d\n", N)
@printf("   distinct (route, Y) pairs       : %d   -> %.2fx redundancy\n", ndistinct, N/ndistinct)
tconsts = let s=0.0
    for r in 1:R, y in unique(Y_NM[route_idx[r],1]); s += 0.0; end
    ts = [@elapsed (for r in 1:R; d=Poisson(mu_post[r]); for n in route_idx[r]; os_consts(d, Y_NM[n,1]); end; end) for _ in 1:5]
    median(ts)
end
tconsts_agg = let
    ts = [@elapsed (for r in 1:R; d=Poisson(mu_post[r]); for y in unique(Y_NM[route_idx[r],1]); os_consts(d, y); end; end) for _ in 1:5]
    median(ts)
end
zfull = ztime(D_post)
@printf("   os_consts, once per observation : %6.1f ms  (%.0f%% of the Z-step)\n", 1e3tconsts, 100tconsts/zfull)
@printf("   os_consts, once per distinct Y  : %6.1f ms  -> saves %.1f ms/iter\n", 1e3tconsts_agg, 1e3*(tconsts-tconsts_agg))
@printf("   implied Z-step if aggregated    : %6.1f ms  (%.2fx)\n", 1e3*(zfull-(tconsts-tconsts_agg)), zfull/(zfull-(tconsts-tconsts_agg)))
