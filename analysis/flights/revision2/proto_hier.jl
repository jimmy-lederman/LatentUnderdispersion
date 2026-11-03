# Prototype for referee comment 2(a): does a hierarchical mu_k across routes change anything?
# Fits ONE variant on the 20% held-out design and reports the held-out information rate,
# the same quantity Table 2's information gain is built from (mean over held-out flights of
# log of the posterior-mean predictive density).
#
# usage: julia --project=. revision2_experiments/flights/proto_hier.jl VARIANT maskSeed chainSeed [D]
#   VARIANT in {medpois, medpois_hier, star, star_hier}
#   D applies to medpois only: 0 = infer D_k, >0 = fix D_k at that value (1 = Poisson baseline)
#
# One variant per process, matching analysis/flights/runflights_heldout.jl -- the model files
# each include the shared helpers, so they cannot be loaded into one session together.
using CSV, DataFrames, Random, Statistics, Printf, JLD

variant   = ARGS[1]
maskSeed  = parse(Int, ARGS[2])
chainSeed = parse(Int, ARGS[3])
Dfix      = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 0

ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
df = select(CSV.read(joinpath(ROOT, "data/flights/flights_final.csv"), DataFrame), Not(1))
Y_NM    = convert(Matrix{Int}, Matrix(select(df, 1)))
I_N3    = convert(Matrix{Int}, Matrix(select(df, 3:4)))
key = I_N3[:,1] .* 1000 .+ I_N3[:,2]
uk = unique(key); R = length(uk); N = length(key)
pos = Dict(k => i for (i,k) in enumerate(uk))
routes_N = [pos[key[n]] for n in 1:N]

Nsamples = 500; nburnin = 1000; nthin = 1

Random.seed!(maskSeed)
mask_NM = rand(N, 1) .< .2
trainrows = findall(mask_NM[:,1] .== 0)
Ntrain = length(trainrows)
routes_Ntrain = routes_N[trainrows]
route_idx_tr = [findall(routes_Ntrain .== r) for r in 1:R]
route_n_tr   = [length(route_idx_tr[r]) for r in 1:R]
datatrain = Dict{String,Any}("Y_NM"=>reshape(Y_NM[trainrows,1],:,1),
                             "route_idx"=>route_idx_tr, "route_n"=>route_n_tr,
                             "routes_N"=>routes_Ntrain)
# full data, for held-out evaluation (state is route-level, so the fitted state applies)
route_idx_full = [findall(routes_N .== r) for r in 1:R]
datafull = Dict{String,Any}("Y_NM"=>Y_NM, "route_idx"=>route_idx_full,
                            "route_n"=>[length(route_idx_full[r]) for r in 1:R],
                            "routes_N"=>routes_N)

a = 1.0; b = 0.01; alpha = 1.0; beta = 1.0; tau2 = 50.0^2; Dmax = 9

if variant == "medpois"
    include(joinpath(ROOT, "models/flights/flights.jl"))
    model     = flights(Ntrain, 1, R, Dmax, a, b, alpha, beta)
    modelfull = flights(N,      1, R, Dmax, a, b, alpha, beta)
    kw = Dfix > 0 ? (constantinit=Dict("D_R"=>fill(Dfix,R)), skipupdatealways=["D_R"]) : NamedTuple()
elseif variant == "medpois_hier"
    include(joinpath(@__DIR__, "flights_hier.jl"))
    # shape a stays at its flat-model value of 1; a0/b0 are weakly informative on the
    # population rate b, which the R=583 likelihood terms dominate anyway
    model     = flights_hier(Ntrain, 1, R, Dmax, a, 1.0, 0.01, alpha, beta)
    modelfull = flights_hier(N,      1, R, Dmax, a, 1.0, 0.01, alpha, beta)
    kw = Dfix > 0 ? (constantinit=Dict("D_R"=>fill(Dfix,R)), skipupdatealways=["D_R"]) : NamedTuple()
elseif variant == "star"
    include(joinpath(ROOT, "models/flights/flights_STAR.jl"))
    model     = flights_STAR(Ntrain, 1, R, a, 1.0, tau2, sqrt, x->x^2)
    modelfull = flights_STAR(N,      1, R, a, 1.0, tau2, sqrt, x->x^2)
    kw = NamedTuple()
elseif variant == "star_hier"
    include(joinpath(@__DIR__, "flights_STAR_hier.jl"))
    model     = flights_STAR_hier(Ntrain, 1, R, a, 1.0, tau2, 1.0, 1.0, sqrt, x->x^2)
    modelfull = flights_STAR_hier(N,      1, R, a, 1.0, tau2, 1.0, 1.0, sqrt, x->x^2)
    kw = NamedTuple()
else
    error("unknown variant $variant")
end

info = Dict("routes_N"=>routes_Ntrain)
# warm up the JIT so compile time is not inside the timed fit
fit(model, datatrain; nsamples=1, nburnin=1, nthin=1, mask=nothing, info=info,
    initseed=chainSeed, verbose=false, kw...)

t = @elapsed samples = fit(model, datatrain; nsamples=Nsamples, nburnin=nburnin, nthin=nthin,
                           mask=nothing, info=info, initseed=chainSeed, verbose=false, kw...)

ir = evaluateInfoRate(modelfull, datafull, samples; info=info, mask=mask_NM, verbose=false)

extra = ""
if variant == "medpois_hier"
    bs = [s["bmu"] for s in samples]
    extra = @sprintf("  b=%.5f (prior mean mu = %.1f)", mean(bs), a/mean(bs))
elseif variant == "star_hier"
    extra = @sprintf("  m=%.3f s2=%.3f", samples[end]["m"], samples[end]["s2"])
end
if haskey(samples[end], "D_R")
    extra *= @sprintf("  meanD=%.3f", mean(samples[end]["D_R"]))
end

@printf("RESULT %-13s mask=%d chain=%d D=%d  inforate=%.6f  time=%.1fs  threads=%d%s\n",
        variant, maskSeed, chainSeed, Dfix, ir, t, Threads.nthreads(), extra)

outdir = joinpath(@__DIR__, "hier_results"); mkpath(outdir)
save(joinpath(outdir, "$(variant)_D$(Dfix)_mask$(maskSeed)_chain$(chainSeed).jld"),
     "variant", variant, "inforate", ir, "time", t, "maskSeed", maskSeed,
     "chainSeed", chainSeed, "Dfix", Dfix, "nthreads", Threads.nthreads())
