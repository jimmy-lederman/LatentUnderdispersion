# A/B: pre-change flights.jl (git HEAD snapshot) vs the current one.
#  1. locate the single largest new-vs-old disagreement over all routes/mu/candidates,
#     then adjudicate it against a 1024-bit BigFloat reference
#  2. end-to-end backward_sample timing, interleaved
using CSV, DataFrames, Random, Statistics, Printf, Distributions
ENV["OSROOT"] = abspath(joinpath(@__DIR__, "..", "..", ".."))
ROOT = ENV["OSROOT"]
module Old; include(joinpath(ENV["OSROOT"], "revision2_experiments/flights/old_flights_snapshot.jl")); end
module New; include(joinpath(ENV["OSROOT"], "models/flights/flights.jl")); end

df = select(CSV.read(joinpath(ROOT,"data/flights/flights_final.csv"), DataFrame), Not(1))
Y_NM = convert(Matrix{Int}, Matrix(select(df,1)))
I_N3 = convert(Matrix{Int}, Matrix(select(df,3:4)))
key = I_N3[:,1].*1000 .+ I_N3[:,2]; uk=unique(key); R=length(uk); N=length(key)
pos = Dict(k=>i for (i,k) in enumerate(uk))
routes_N = [pos[key[n]] for n in 1:N]
route_idx = [findall(routes_N .== r) for r in 1:R]
route_n = [length(route_idx[r]) for r in 1:R]
Dmax = 9

bigpois(mu,k) = (m=BigFloat(mu); exp(-m)*m^k/factorial(big(k)))
truth(y,mu,D,j) = setprecision(BigFloat, 1024) do
    F0 = y>0 ? sum(bigpois(mu,k) for k in 0:y-1) : BigFloat(0)
    f = bigpois(mu,y); S = BigFloat(1)-F0-f; S<0 && (S=BigFloat(0))
    s = BigFloat(0)
    for a in 0:j-1, b in 0:D-j
        e=D-a-b; e<1 && continue
        s += factorial(big(D))/(factorial(big(a))*factorial(big(e))*factorial(big(b)))*F0^a*f^e*S^b
    end
    Float64(log(s))
end

function worst_disagreement()
    best = (0.0, 0, 0.0, 0, 0)   # reldiff, y, mu, D, j
    nfin = 0; nfixed = 0
    for r in 1:R, m in (0.8, 1.0, 1.25)
        ys = Y_NM[route_idx[r],1]; isempty(ys) && continue
        mu = mean(ys)*m
        for y in unique(ys), D in 1:2:Dmax
            j = (D÷2)+1
            ov = D==1 ? logpdf(Poisson(mu),y) : logpdf(OrderStatistic(Poisson(mu),D,j), y)
            nv = D==1 ? logpdf(Poisson(mu),y) :
                 New.logpmf_orderstat_grid_cached(cdf(Poisson(mu),y), pdf(Poisson(mu),y), D, j)
            if isfinite(ov)
                nfin += 1
                rd = abs(nv-ov)/max(abs(ov),1.0)
                rd > best[1] && (best = (rd, y, mu, D, j))
            else
                isfinite(nv) && (nfixed += 1)
            end
        end
    end
    best, nfin, nfixed
end
println("="^74)
println("1. ACCURACY: largest per-term new-vs-old disagreement over all routes x 3 mu")
(best, nfin, nfixed) = worst_disagreement()
@printf("   finite terms compared: %d      old -Inf now finite: %d\n", nfin, nfixed)
rd,y,mu,D,j = best
@printf("   worst case: Y=%d  mu=%.3f  D=%d  j=%d   (relative gap %.2e)\n", y,mu,D,j,rd)
nv = New.logpmf_orderstat_grid_cached(cdf(Poisson(mu),y), pdf(Poisson(mu),y), D, j)
ov = logpdf(OrderStatistic(Poisson(mu),D,j), y); t = truth(y,mu,D,j)
@printf("     new  = %.6f   (rel err vs BigFloat %.2e)\n", nv, abs(nv-t)/abs(t))
@printf("     old  = %.6f   (rel err vs BigFloat %.2e)\n", ov, abs(ov-t)/abs(t))
@printf("     truth= %.6f\n", t)
@printf("   --> %s is the accurate one\n", abs(nv-t) < abs(ov-t) ? "NEW" : "OLD")

println("\n2. END-TO-END backward_sample, interleaved (nthreads=$(Threads.nthreads()))")
routes_R2 = Matrix{Any}(undef, R, 4)
for r in 1:R; routes_R2[r,1]=route_idx[r]; routes_R2[r,2]=route_n[r]; routes_R2[r,3]=0; routes_R2[r,4]=0; end
function timeit()
    dataold = Dict{String,Any}("Y_NM"=>Y_NM,"routes_R2"=>routes_R2,"routes_N"=>routes_N)
    datanew = Dict{String,Any}("Y_NM"=>Y_NM,"route_idx"=>route_idx,"route_n"=>route_n,"routes_N"=>routes_N)
    mo_ = Old.flights(N,1,R,Dmax,1.0,0.01,1.0,1.0); mn_ = New.flights(N,1,R,Dmax,1.0,0.01,1.0,1.0)
    Random.seed!(7); so = Old.sample_prior(mo_)
    Random.seed!(7); sn = New.sample_prior(mn_)
    for _ in 1:5
        ~, so = Old.backward_sample(mo_, dataold, so, nothing)
        ~, sn = New.backward_sample(mn_, datanew, sn, nothing)
    end
    to = Float64[]; tn = Float64[]
    for _ in 1:5
        push!(to, @elapsed ((~, so) = Old.backward_sample(mo_, dataold, so, nothing)))
        push!(tn, @elapsed ((~, sn) = New.backward_sample(mn_, datanew, sn, nothing)))
    end
    median(to), median(tn), so, sn
end
to, tn, so, sn = timeit()
@printf("   per iteration: old %.1f ms   new %.1f ms   speedup %.2fx\n", 1e3to, 1e3tn, to/tn)
@printf("   implied per chain (1500 iters): old %.1f s -> new %.1f s\n", 1500to, 1500tn)
@printf("   D posterior sanity  old: mean D %.3f    new: mean D %.3f\n",
        mean(so["D_R"]), mean(sn["D_R"]))
println("="^74)
