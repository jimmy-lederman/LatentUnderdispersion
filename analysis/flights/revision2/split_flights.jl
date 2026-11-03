# Per-block split of backward_sample, old vs new, using skipupdatealways to isolate the D update.
using CSV, DataFrames, Random, Statistics, Printf, Distributions
ENV["OSROOT"] = abspath(joinpath(@__DIR__, "..", "..", ".."))
ROOT = ENV["OSROOT"]
module Old; include(joinpath(ENV["OSROOT"], "revision2_experiments/flights/old_flights_snapshot.jl")); end
module New; include(joinpath(ENV["OSROOT"], "models/flights/flights.jl")); end
df = select(CSV.read(joinpath(ROOT,"data/flights/flights_final.csv"), DataFrame), Not(1))
Y_NM = convert(Matrix{Int}, Matrix(select(df,1)))
I_N3 = convert(Matrix{Int}, Matrix(select(df,3:4)))
key = I_N3[:,1].*1000 .+ I_N3[:,2]; uk=unique(key); R=length(uk); N=length(key)
pos = Dict(k=>i for (i,k) in enumerate(uk)); routes_N=[pos[key[n]] for n in 1:N]
route_idx=[findall(routes_N .== r) for r in 1:R]; route_n=[length(route_idx[r]) for r in 1:R]
Dmax=9
routes_R2 = Matrix{Any}(undef,R,4)
for r in 1:R; routes_R2[r,1]=route_idx[r]; routes_R2[r,2]=route_n[r]; routes_R2[r,3]=0; routes_R2[r,4]=0; end

function run()
    dold = Dict{String,Any}("Y_NM"=>Y_NM,"routes_R2"=>routes_R2,"routes_N"=>routes_N)
    dnew = Dict{String,Any}("Y_NM"=>Y_NM,"route_idx"=>route_idx,"route_n"=>route_n,"routes_N"=>routes_N)
    mo=Old.flights(N,1,R,Dmax,1.0,0.01,1.0,1.0); mn=New.flights(N,1,R,Dmax,1.0,0.01,1.0,1.0)
    Random.seed!(7); so=Old.sample_prior(mo); Random.seed!(7); sn=New.sample_prior(mn)
    for _ in 1:5
        ~,so=Old.backward_sample(mo,dold,so,nothing); ~,sn=New.backward_sample(mn,dnew,sn,nothing)
    end
    fo=Float64[];fn=Float64[];zo=Float64[];zn=Float64[]
    for _ in 1:5
        push!(fo,@elapsed ((~,so)=Old.backward_sample(mo,dold,so,nothing)))
        push!(fn,@elapsed ((~,sn)=New.backward_sample(mn,dnew,sn,nothing)))
        push!(zo,@elapsed ((~,so)=Old.backward_sample(mo,dold,so,nothing,skipupdatealways=["D_R"])))
        push!(zn,@elapsed ((~,sn)=New.backward_sample(mn,dnew,sn,nothing,skipupdatealways=["D_R"])))
    end
    median(fo),median(fn),median(zo),median(zn),so,sn
end
fo,fn,zo,zn,so,sn = run()
@printf("                     old        new     speedup\n")
@printf("full iteration    %6.1f ms  %6.1f ms   %5.2fx\n", 1e3fo,1e3fn,fo/fn)
@printf("Z-step + mu upd.  %6.1f ms  %6.1f ms   %5.2fx\n", 1e3zo,1e3zn,zo/zn)
@printf("D-update (diff)   %6.1f ms  %6.1f ms   %5.2fx\n", 1e3(fo-zo),1e3(fn-zn),(fo-zo)/(fn-zn))
@printf("D-update share       %4.0f%%      %4.0f%%\n", 100(fo-zo)/fo, 100(fn-zn)/fn)
@printf("mean D  old %.3f   new %.3f\n", mean(so["D_R"]), mean(sn["D_R"]))
