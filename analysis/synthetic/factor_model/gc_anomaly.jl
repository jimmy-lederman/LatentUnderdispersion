# Investigate why STAR-NN underperforms on the GC (gamma-count) dataset
# (-1.36/-1.40 vs -1.00..-1.15 for every other model) while (a) MedPois with
# the SAME priors is the best model and (b) Gaussian-prior STAR with the SAME
# likelihood is fine.
#
# Probes, per seed 1:5, for MedPois / STAR id / STAR-NN id / STAR-NN sqrt:
#   1. heldout info rate split by observed count magnitude (terciles) —
#      does the deficit concentrate in small or large counts?
#   2. posterior sigma2 for the two STAR variants — is the shared latent
#      variance being forced somewhere different under non-negative priors?
#   3. per-heldout-entry posterior lppd and posterior-mean mu — written to
#      CSV for scatter plots (gc_anomaly_entries.csv).
#
# Usage: julia --project=. revision2_experiments/star_nonneg/gc_anomaly.jl

include("../../../models/STARmodels/revision2/STARMFNN.jl")
include("../../../models/STARmodels/STARMF.jl")
include("../../../models/other_models/OrderStatisticPoissonMFprior.jl")
include("../../../revison_experiments/mcmc_stuff.jl")
using CSV, DataFrames
using Random
using Statistics
using Printf

const NSAMPLES = 500
const NBURNIN = 5000
const NTHIN = 5
const NCHAINS = 4
const K = 3

datadir = joinpath(@__DIR__, "../../../revison_experiments/factorexperiment/data")
mat = Matrix(CSV.read(joinpath(datadir, "GCfactor.csv"), DataFrame))[1:end, 2:end]
N, M = size(mat)
data = Dict("Y_NM" => mat)

vals = sort(vec(mat))
@printf("GC data: %dx%d, min %d, median %.0f, mean %.2f, max %d; quantiles 10/25/50/75/90: %s\n",
        N, M, minimum(vals), median(vals), mean(vals), maximum(vals),
        string([quantile(vals, q) for q in [.1, .25, .5, .75, .9]]))
cut1 = quantile(vals, 1 / 3)
cut2 = quantile(vals, 2 / 3)
@printf("tercile cutoffs: <=%.0f, <=%.0f, rest\n\n", cut1, cut2)
flush(stdout)

models = [
    ("MedPois",      () -> OrderStatisticPoissonMF(N, M, K, 1.0, 1.0, 1.0, 0.01, 15, 2, 0.5),
                     Dict(:constantinit => Dict("D" => 1), :skipupdate => ["D"])),
    ("STAR id",      () -> STARMF(N, M, K, 1.0, 1.0, identity, identity), Dict()),
    ("STAR-NN id",   () -> STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity), Dict()),
    ("STAR-NN sqrt", () -> STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, sqrt, x -> x^2), Dict()),
]

rows = []  # per-heldout-entry records for CSV

for seed in 1:5
    Random.seed!(seed)
    mask = rand(N, M) .< 0.2
    heldout = [(i, j) for i in 1:N for j in 1:M if mask[i, j]]
    for (mname, makemodel, opts) in models
        model = makemodel()
        samples_lst = []
        for ch in 1:NCHAINS
            s = fit(model, copy(data); nsamples=NSAMPLES, nburnin=NBURNIN,
                    nthin=NTHIN, mask=mask, initseed=seed * 1000 + ch,
                    verbose=false, opts...)
            push!(samples_lst, s)
        end
        allsamples = vcat(samples_lst...)
        S = length(allsamples)

        ir = evaluateInfoRate(model, data, allsamples, mask=mask, verbose=false)
        irsplit = evaluateInfoRateSplit3(model, data, allsamples, mask=mask,
                                         verbose=false, cutoff1=cut1, cutoff2=cut2)

        sig = mname in ("STAR id", "STAR-NN id", "STAR-NN sqrt") ?
              [allsamples[s]["sigma2"] for s in 1:S] : Float64[]
        signote = isempty(sig) ? "" :
                  @sprintf(" | sigma2 mean %.2f [%.2f, %.2f]", mean(sig),
                           quantile(sig, 0.025), quantile(sig, 0.975))

        @printf("seed %d %-13s ir %8.4f | terciles %8.4f %8.4f %8.4f%s\n",
                seed, mname, ir, irsplit[1], irsplit[2], irsplit[3], signote)
        flush(stdout)

        # per-entry lppd and posterior mean mu
        for (i, j) in heldout
            lliks = [evalulateLogLikelihood(model, allsamples[s], data, nothing, i, j) for s in 1:S]
            lppd = logsumexpvec(lliks) - log(S)
            muhat = mean(dot(allsamples[s]["U_NK"][i, :], allsamples[s]["V_KM"][:, j]) for s in 1:S)
            push!(rows, (seed=seed, model=mname, i=i, j=j, y=mat[i, j], lppd=lppd, muhat=muhat))
        end
    end
end

df = DataFrame(rows)
CSV.write(joinpath(@__DIR__, "gc_anomaly_entries.csv"), df)
println("\nwrote gc_anomaly_entries.csv (", nrow(df), " rows)")
