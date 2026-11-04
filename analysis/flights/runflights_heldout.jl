# Section 7.1 / Appendix E -- one held-out flights run.
#
#   julia --project=. analysis/flights/runflights_heldout.jl <maskSeed> <chainSeed> <D> <type> <g>
#
#   type 1 = MedPoisson, hierarchical mu   type 3 = MedPoisson, flat mu   type 5 = MedNB
#   type 2 = STAR,       hierarchical mu   type 4 = STAR,       flat mu
#   D = 0 infers D_k, D > 0 fixes it.      g: 1 = identity, 2 = sqrt.
#
# THE GRID THE PAPER REPORTS -- 8 arms x 5 masks (101-105) x 4 chains (1-4) = 160 runs:
#
#   0 1 0   MedPois hier, D_k inferred
#   1 1 0   MedPois hier, D_k = 1      <- the baseline the gain is measured against
#   3 1 0   MedPois hier, D_k = 3
#   5 1 0   MedPois hier, D_k = 5
#   7 1 0   MedPois hier, D_k = 7
#   9 1 0   MedPois hier, D_k = 9
#   0 2 2   STAR hier, g = sqrt
#   9 5 0   MedNB, D_k = 9 fixed
#
# summarize_flights.jl holds this same list in CONFIGS/BASELINES/MASKS/CHAINS and is the
# authority; the flat-mu arms (types 3 and 4) were dropped so every reported model carries
# the hierarchical mu_k prior and the whole table comes from one commit.
#
# HOW THE REPORTED RUNS WERE MADE. Table E.1 reports wall-clock, so the run conditions are
# part of the result:
#
#   JULIA_NUM_THREADS=1   every model single-threaded. The models thread different numbers
#                         of loops, so multi-threaded timings are not comparable between
#                         them. This is NOT the Julia default -- set it explicitly.
#   FLIGHTS_DEDICATED=1   set only when the run had the machine to itself. Chains run
#                         concurrently inflate wall-clock by 25-35%. The flag is recorded
#                         in the .jld but summarize_flights.jl does NOT filter on it, so a
#                         contended run will silently produce inflated timings in Table E.1.
#                         Statistical results (samples, information gain, ESS) are unaffected.
#
# Runs are independent and each writes its own .jld, so a campaign is just a loop over the
# grid above and is safe to resume -- re-running skips nothing, so delete or guard on the
# output file if you restart. Output lands in output/flights/revisionsamples/, which
# summarize_flights.jl reads to build Table 2 and Table E.1.
#
# The SLURM driver that produced the published runs is archived, unmaintained, under
# analysis/flights/older_runflights/revision2/cluster/; it is specific to one cluster's
# quota and node layout and is not needed to reproduce anything.

println(Threads.nthreads())

using CSV
using DataFrames
using Random
using JLD
using Base.Filesystem

maskSeed = parse(Int, ARGS[1])
chainSeed = parse(Int, ARGS[2])
D = parse(Int, ARGS[3])
type = parse(Int, ARGS[4])
g = parse(Int, ARGS[5])
T = 99 #because running on full

ROOTDIR = joinpath(@__DIR__, "../..")

datafile = joinpath(ROOTDIR, "data/flights/flights_final.csv")
df = CSV.read(datafile, DataFrame)
df = select(df, Not(1))
Y_NM = convert(Matrix{Int}, Matrix(select(df, 1)))
dist_NM = convert(Matrix{Int}, Matrix(select(df, 2)))
I_N3 = convert(Matrix{Int}, Matrix(select(df, 3:4)))

data = Dict("Y_NM"=>Y_NM)
info = Dict("I_N3"=>I_N3, "dist_NM"=>dist_NM)

home_N = info["I_N3"][:,1]
away_N = info["I_N3"][:,2]
dist_NM = info["dist_NM"]
N = length(home_N)

routes_R4 = Vector{Any}()
for t1 in 1:T
    for t2 in 1:T
        bitvector = home_N .== t1 .&& away_N .== t2
        if sum(bitvector) != 0
            indices = findall(bitvector)
            distances = dist_NM[indices, 1]
            @assert all(x -> x == distances[1], distances) "Not all distances are equal"
            push!(routes_R4, [t1,t2,indices, distances[1],Y_NM[indices,1],length(indices)])
        end
    end
end
routes_R4 = Matrix(hcat(routes_R4...)')
routes_N = zeros(Int, N)
for n in 1:N
    t1 = home_N[n]
    t2 = away_N[n]
    routes_N[n] = findfirst(r -> r[1] == t1 && r[2] == t2, eachrow(routes_R4))
end
I_N3 = hcat(I_N3, routes_N)


R = size(routes_R4)[1]

N = size(Y_NM)[1]
M = size(Y_NM)[2]
a =1
b =.01
alpha = beta = 1 #Beta(1,1) prior on rho in both MedPois models AND on the
                 #InverseGamma(1,1) for sigma2_k in both STAR models -- it IS used
tau2 = 50^2
gforwards = [x -> x, sqrt]
gbakwards = [x -> x, x -> x^2]

Nsamples = 500
nbunrin = 1000
nthin = 1


Random.seed!(maskSeed)
mask_NM = rand(N, M) .< .2

#need to format things such that the model doesn't see the test data at all
Ntest = sum(mask_NM)
Ntrain = N - Ntest
routes_Ntrain = routes_N[mask_NM[:,1] .== 0]
#per-route training indices and counts, held as concrete types: routes_R4 is a Matrix{Any},
#so indexing it inside the models' route loops forces a dynamic dispatch on every access
route_idx = [findall(routes_Ntrain .== r) for r in 1:R]
route_n = [length(route_idx[r]) for r in 1:R]
datatrain = Dict{String,Any}(
    "Y_NM"=>reshape(data["Y_NM"][mask_NM .== 0],:,1),
    "route_idx"=>route_idx,
    "route_n"=>route_n,
    "routes_N"=>routes_Ntrain)
info = Dict("routes_R2"=>routes_R4[:,3:6], "routes_N"=>routes_Ntrain)
# type 1 = MedPoisson, type 2 = STAR. Both use the hierarchical mu_k prior (referee 2(a)):
# the prior on mu_k is learned across routes rather than fixed. Types 3 and 4 are the flat
# priors of the original submission, kept so the hierarchical-vs-flat comparison is
# reproducible.
Dmax = 9
# Hyperprior on the population rate of mu_k (and of r_k in the MedNB model).
# E[b] = a0/b0 = 0.01, so E[mu] = a/E[b] = 100 -- the same prior mean as the submitted
# flat model's mu ~ Gamma(1, 0.01). The CONCENTRATION matters as much as the mean: with
# a0 = 1 a single draw of b moves every route's mu together over four orders of
# magnitude, and draws that land with mu >> Y break sampleSumGivenOrderStatistic
# ("Unsupported order |nu| > 50"). At a0 = 100 (CV 0.1) the population scale is pinned,
# every model initialises from its own prior, and no data-driven seeding is needed.
# The posterior is unaffected: b | . ~ Gamma(a0 + R*a, b0 + sum(mu)) with R = 583 routes
# and sum(mu) ~ 79,000, so the hyperprior contributes <1% of either parameter.
a0 = 100.0; b0 = 10000.0
c0 = 1.0; d0 = 1.0      # hyperprior on the population variance of mu_k (STAR)
# D > 0 fixes D_k at that value: `constantinit` pins it, restored by fit after every sweep
Dkw = D > 0 ? (constantinit=Dict("D_R"=>fill(D,R)),) : NamedTuple()

if type == 1
    include(joinpath(ROOTDIR, "models/flights/flights_hier.jl"))
    model = flights_hier(Ntrain, M, R, Dmax, a, a0, b0, alpha, beta)
elseif type == 2
    include(joinpath(ROOTDIR, "models/flights/flights_STAR_hier.jl"))
    model = flights_STAR_hier(Ntrain, M, R, alpha, beta, tau2, c0, d0, gforwards[g], gbakwards[g])
elseif type == 3
    include(joinpath(ROOTDIR, "models/flights/flights.jl"))
    model = flights(Ntrain, M, R, Dmax, a, b, alpha, beta)
elseif type == 4
    include(joinpath(ROOTDIR, "models/flights/flights_STAR.jl"))
    model = flights_STAR(Ntrain, M, R, alpha, beta, tau2, gforwards[g], gbakwards[g])
elseif type == 5
    # median-of-D Negative Binomial, D_k inferred. Initialised from its own prior like
    # every other model -- the concentrated hyperprior above is what makes that work.
    include(joinpath(ROOTDIR, "models/flights/flights_mednb.jl"))
    model = flights_mednb(Ntrain, M, R, Dmax, a, a0, b0, alpha, beta, 1.0, 1.0)
else
    error("unknown type $type (1=MedPois hier, 2=STAR hier, 3=MedPois flat, 4=STAR flat, 5=MedNB)")
end

# warm up the JIT so compile time is not inside the timed fit
fit(model, datatrain; nsamples=1, nburnin=1, nthin=1, mask=nothing, info=info,
    initseed=chainSeed, verbose=false, Dkw...)

t = @elapsed samples = fit(model, datatrain; nsamples=Nsamples, nburnin=nbunrin, nthin=nthin,
                           mask=nothing, info=info, initseed=chainSeed, verbose=true, Dkw...)

samplesnew = type == 5 ?
    [Dict("r_R"=>s["r_R"], "p_R"=>s["p_R"], "D_R"=>s["D_R"]) for s in samples] :
    (type == 1 || type == 3) ?
        [Dict("U_R"=>s["U_R"], "D_R"=>s["D_R"]) for s in samples] :
        [Dict("U_R"=>s["U_R"], "sigma2_R"=>s["sigma2_R"]) for s in samples]

# ---- held-out predictive density, retained PER DRAW ------------------------------------
# This is the input to both the information gain in Table 2 and the ESS diagnostics, so it
# is computed once here and saved rather than recomputed from `samples` for every chain.
# The full model (all N rows) is used because the fitted state is route-level.
modelfull = type == 1 ? flights_hier(N, M, R, Dmax, a, a0, b0, alpha, beta) :
            type == 2 ? flights_STAR_hier(N, M, R, alpha, beta, tau2, c0, d0, gforwards[g], gbakwards[g]) :
            type == 3 ? flights(N, M, R, Dmax, a, b, alpha, beta) :
            type == 5 ? flights_mednb(N, M, R, Dmax, a, a0, b0, alpha, beta, 1.0, 1.0) :
                        flights_STAR(N, M, R, alpha, beta, tau2, gforwards[g], gbakwards[g])
route_idx_full = [findall(routes_N .== r) for r in 1:R]
datafull = Dict{String,Any}("Y_NM"=>Y_NM, "route_idx"=>route_idx_full,
                            "route_n"=>[length(route_idx_full[r]) for r in 1:R],
                            "routes_N"=>routes_N)

heldout_rows = findall(mask_NM[:,1])
S = length(samplesnew)
t_eval = @elapsed begin
    # loglik_SH[s, h] = log p(y_h | theta_s) for held-out flight h and draw s
    loglik_SH = Matrix{Float64}(undef, S, length(heldout_rows))
    for (h, row) in enumerate(heldout_rows), s in 1:S
        loglik_SH[s, h] = evalulateLogLikelihood(modelfull, samplesnew[s], datafull, info, row, 1)
    end
end
# per-draw scalar functional (for ESS / Rhat on the predictive density)
heldout_loglik_draws = vec(sum(loglik_SH, dims=2))
# per-cell log posterior-mean predictive density (for information gain, incl. on subsets)
heldout_logmeanexp_cells = [logsumexpvec(loglik_SH[:, h]) - log(S) for h in 1:length(heldout_rows)]
inforate = sum(heldout_logmeanexp_cells) / length(heldout_rows)

gitcommit = try readchomp(`git -C $ROOTDIR rev-parse --short HEAD`) catch; "unknown" end

params = [maskSeed,chainSeed,D,type,g]
folder = joinpath(ROOTDIR, "output/flights/revisionsamples/")
mkpath(folder)  #the samples subfolder itself, not just output/flights/
# MedNB p-update variants write to distinct files so a comparison run cannot clobber the
# campaign's (archived under older_runflights/revision2/pmove/). Empty tag = default :mh10.
ptag = (type == 5 && get(ENV, "MEDNB_P_MODE", "mh10") != "mh10") ? "_" * ENV["MEDNB_P_MODE"] : ""

name = type == 1 ? "MedPoissonD$(D)" :
       type == 2 ? "STARg$(g)" :
       type == 3 ? "MedPoissonFlatD$(D)" :
       type == 5 ? "MedNBD$(D)$(ptag)" : "STARFlatg$(g)"
save(folder*"$(name)mask$(maskSeed)chain$(chainSeed).jld",
     "params", params,                 # [maskSeed, chainSeed, D, type, g]
     "samples", samplesnew,
     "mask", mask_NM,
     # --- timing: fit only; the JIT warm-up and the evaluation below are excluded from `time`
     "time", t,
     "time_eval", t_eval,
     # --- sampler effort, so `time` can be converted to per-iteration cost after the fact
     "nsamples", Nsamples, "nburnin", nbunrin, "nthin", nthin,
     "nsweeps", nbunrin + nthin*Nsamples,
     # --- model/prior settings, so the model can be rebuilt for any later analysis
     "hypers", Dict("a"=>a, "b"=>b, "a0"=>a0, "b0"=>b0, "alpha"=>alpha, "beta"=>beta,
                    "tau2"=>tau2, "c0"=>c0, "d0"=>d0, "Dmax"=>Dmax, "maskfrac"=>0.2),
     # --- held-out predictive quantities (per draw, and per cell)
     "heldout_loglik_draws", heldout_loglik_draws,
     "heldout_logmeanexp_cells", heldout_logmeanexp_cells,
     "heldout_rows", heldout_rows,
     "inforate", inforate,
     "ntrain", Ntrain, "ntest", Ntest,
     # --- environment, without which a timing table is not interpretable
     "nthreads", Threads.nthreads(), "julia", string(VERSION),
     "cpu", Sys.CPU_NAME, "ncores", Sys.CPU_THREADS, "gitcommit", gitcommit,
     "hostname", gethostname(), "slurmjob", get(ENV, "SLURM_JOB_ID", ""),
     # Set FLIGHTS_DEDICATED=1 only when this run had the machine to itself. Chains run
     # concurrently (e.g. under xargs -P) inflate wall-clock by 25-35% through contention,
     # so the summary script must use only dedicated runs for the timing column. The
     # statistical results (samples, information gain, ESS) are unaffected by contention.
     "dedicated", get(ENV, "FLIGHTS_DEDICATED", "0") == "1")
