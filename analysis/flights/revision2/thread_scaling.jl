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
function go()
    Random.seed!(7); s = sample_prior(model)
    for _ in 1:8; ~, s = backward_sample(model, data, s, nothing); end
    full = median([@elapsed ((~,s)=backward_sample(model,data,s,nothing)) for _ in 1:7])
    noD  = median([@elapsed ((~,s)=backward_sample(model,data,s,nothing,skipupdatealways=["D_R"])) for _ in 1:7])
    full, noD, mean(s["D_R"]), sum(s["D_R"])
end
f,z,md,sd = go()
@printf("threads=%2d   full %6.1f ms   Z+mu %6.1f ms   D-upd %5.1f ms   meanD %.3f  sumD %d\n",
        Threads.nthreads(), 1e3f, 1e3z, 1e3(f-z), md, sd)
