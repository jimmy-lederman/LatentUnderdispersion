# A/B for flights_STAR: g::Function -> parametric struct, plus g(0)/sqrt(sigma2) hoists.
using CSV, DataFrames, Random, Statistics, Printf, Distributions
ENV["OSROOT"] = abspath(joinpath(@__DIR__, "..", "..", ".."))
ROOT = ENV["OSROOT"]
module OldS; include(joinpath(ENV["OSROOT"], "revision2_experiments/flights/old_flights_STAR_snapshot.jl")); end
module NewS; include(joinpath(ENV["OSROOT"], "models/flights/flights_STAR.jl")); end
df = select(CSV.read(joinpath(ROOT,"data/flights/flights_final.csv"), DataFrame), Not(1))
Y_NM = convert(Matrix{Int}, Matrix(select(df,1)))
I_N3 = convert(Matrix{Int}, Matrix(select(df,3:4)))
key = I_N3[:,1].*1000 .+ I_N3[:,2]; uk=unique(key); R=length(uk); N=length(key)
pos=Dict(k=>i for (i,k) in enumerate(uk)); routes_N=[pos[key[n]] for n in 1:N]
route_idx=[findall(routes_N .== r) for r in 1:R]; route_n=[length(route_idx[r]) for r in 1:R]
routes_R2=Matrix{Any}(undef,R,4)
for r in 1:R; routes_R2[r,1]=route_idx[r]; routes_R2[r,2]=route_n[r]; routes_R2[r,3]=0; routes_R2[r,4]=0; end

function run(gf, gb, label)
    dold=Dict{String,Any}("Y_NM"=>copy(Y_NM),"routes_R2"=>routes_R2,"routes_N"=>routes_N)
    dnew=Dict{String,Any}("Y_NM"=>copy(Y_NM),"route_idx"=>route_idx,"route_n"=>route_n,"routes_N"=>routes_N)
    mo=OldS.flights_STAR(N,1,R,1.0,1.0,2500.0,gf,gb)
    mn=NewS.flights_STAR(N,1,R,1,1,50^2,gf,gb)
    Random.seed!(3); so=OldS.sample_prior(mo); Random.seed!(3); sn=NewS.sample_prior(mn)
    for _ in 1:3
        ~,so=OldS.backward_sample(mo,dold,so,nothing); ~,sn=NewS.backward_sample(mn,dnew,sn,nothing)
    end
    to=Float64[];tn=Float64[]
    for _ in 1:7
        push!(to,@elapsed ((~,so)=OldS.backward_sample(mo,dold,so,nothing)))
        push!(tn,@elapsed ((~,sn)=NewS.backward_sample(mn,dnew,sn,nothing)))
    end
    @printf("STAR g=%-8s  old %6.1f ms   new %6.1f ms   speedup %.2fx\n",
            label, 1e3median(to), 1e3median(tn), median(to)/median(tn))
    # distributional sanity: same seed, compare posterior means of U_R after equal sweeps
    @printf("   mean U_R  old %.4f   new %.4f   (independent streams, sanity only)\n",
            mean(so["U_R"]), mean(sn["U_R"]))
end
println("interleaved, nthreads=$(Threads.nthreads())")
run(identity, x->x, "identity")
run(sqrt, x->x^2, "sqrt")
