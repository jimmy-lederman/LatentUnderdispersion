# Rebuild the Section 7.2 structure-figure inputs (Figure COVID_structure) from the eps = 0
# grid, replacing the hand-maintained CSVs under figures/covid/structure/full_samples_usa.
#
# The old path (timecomponent.ipynb) loaded a chain file and took ONE posterior draw:
#     sample = vcat(sample1)[end]
#     CSV.write("revision_U_NK5D.csv", DataFrame(sample["U_NK"], :auto))
# That is not available any more and not worth restoring. The durable companion drops the
# theta trace on purpose -- it is the single largest array in the file -- and keeps only the
# per-segment sufficient statistics S1th/S2th. So theta here is a POSTERIOR MEAN, recovered
# as sum(S1th) / sum(segn) over the post-burn-in segments. phi keeps its full trace, and is
# averaged over the same window so the two are consistent.
#
# Two consequences for the figure, both wanted:
#   * the county maps are smoother than the old single-draw maps, because they no longer
#     carry one draw's Monte Carlo noise;
#   * theta is on the SIMPLEX in this parameterisation (each factor's loadings sum to 1), so
#     phi carries the whole scale. The old notebook's hardcoded ylims=(0, 2.75) / yticks
#     [0, 1.5, 3, 4.5] are for the old unnormalised scale and will NOT fit; the companion
#     script writes the observed range instead of guessing.
#
# Factors are permutable, so an index in a fresh run means nothing. The paper's caption tells
# a chronological story (k = 1 the initial wave, k = 2 the Southeast, k = 3 the flu-season
# resurgence), so the columns are REORDERED by the PEAK DAY of phi, earliest first.
# The centroid and mass share of every factor are printed so the caption can be checked
# against the run rather than assumed.
#
# Usage:
#   julia --project=. revision2_experiments/covid/export_structure_csv.jl [cell] [chain] [outdir]
# defaults: D0_mask101, chain 1, figures/covid/structure/full_samples_usa

using JLD, CSV, DataFrames, Statistics, Printf, LinearAlgebra

const ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
const GRID = joinpath(ROOT, "output/covid", get(ENV, "INFOGAINDIR", "infogain_eps0"))

cell   = length(ARGS) >= 1 ? ARGS[1] : "D0_mask101"
chain  = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
outdir = length(ARGS) >= 3 ? ARGS[3] :
         joinpath(ROOT, "figures/covid/structure/full_samples_usa")

cfile(c) = joinpath(GRID, cell, "summary_chain$(c).jld")

# theta posterior mean from the per-segment sufficient statistics. segn covers EVERY sweep,
# warm-up included, so the burn-in segments have to be dropped: with nseg segments of equal
# length, burnin sweeps span the first burnin/(nsweeps/nseg) of them. Getting this wrong
# silently mixes warm-up into the figure, which is exactly the kind of error that does not
# announce itself -- the maps would just look slightly wrong.
function theta_mean(d)
    S1 = d["S1th"]::Array{Float32,3}
    segn = d["segn"]::Vector{Int}
    nseg = length(segn)
    per  = d["nsweeps"] ÷ nseg
    first_keep = div(d["burnin"], per) + 1
    @assert first_keep <= nseg "burn-in covers every segment; nothing to average"
    kept = first_keep:nseg
    ndraw = sum(segn[kept])
    return dropdims(sum(S1[:, :, kept], dims=3), dims=3) ./ ndraw, kept, ndraw
end

function phi_mean(d)
    ph = d["ph"]::Vector{Matrix{Float32}}
    sw = d["sw"]::Vector{Int}
    keep = findall(>(d["burnin"]), sw)
    return mean(ph[keep]), length(keep)
end

isfile(cfile(chain)) || error("no companion at $(cfile(chain))")
d = load(cfile(chain))
TH, kept, nth = theta_mean(d)        # N x K
PH, nph = phi_mean(d)                # K x M
K, M = size(PH); N = size(TH, 1)

@printf("cell %s chain %d: N=%d K=%d M=%d, theta over %d draws (segments %s), phi over %d\n",
        cell, chain, N, K, M, nth, string(kept), nph)
@printf("  theta column sums (1.0 each => simplex parameterisation): %s\n",
        string(round.(vec(sum(TH, dims=1)), digits=3)))

# ---- order the factors chronologically so the caption's k = 1,2,3 story still holds -------
centroid(k) = sum((1:M) .* PH[k, :]) / sum(PH[k, :])
peakday(k)  = argmax(PH[k, :])
share(k)    = sum(PH[k, :]) / sum(PH)
# Ordered by PEAK, not by centroid. The centroid is a mass-weighted mean day, and under the
# simplex parameterisation phi carries the national case scale, which grows about five orders
# of magnitude across 2020 -- so the centroid tracks that baseline growth rather than the wave,
# and factors with clearly separated peaks come out with near-identical centroids. On chain 1
# the April / May / July factors score 145.0 / 142.6 / 146.2, a 4-day spread for peaks 100 days
# apart. Ordering by argmax puts the same wave at the same index across chains; ordering by
# centroid does not.
ord = sortperm([peakday(k) for k in 1:K])
println("\nfactors, reordered earliest-peak first:")
println("  new k   old k   peak (day)   centroid (day)   mass share   phi max")
for (newk, oldk) in enumerate(ord)
    @printf("  %5d   %5d   %10d   %14.1f   %10.3f   %10.4g\n",
            newk, oldk, peakday(oldk), centroid(oldk), share(oldk), maximum(PH[oldk, :]))
end

# ---- cross-chain cosine, so "the factors we show are similar" is checked, not assumed -----
# Compared on phi because that is what the alignment in summarize_covid.jl uses, and on the
# REORDERED columns, which is what the figure will actually draw.
others = [c for c in 1:4 if c != chain && isfile(cfile(c))]
if isempty(others)
    println("\nno sibling chains present; cross-chain similarity not checked")
else
    println("\nper-factor cosine of phi against the other chains (each matched to its best")
    println("counterpart, so a permutation does not read as disagreement):")
    @printf("  %-8s %s\n", "new k", join([@sprintf("chain %d", c) for c in others], "   "))
    for (newk, oldk) in enumerate(ord)
        v = PH[oldk, :] ./ norm(PH[oldk, :])
        cs = String[]
        for c in others
            Q = phi_mean(load(cfile(c)))[1]
            best = maximum(abs(dot(v, Q[j, :] ./ norm(Q[j, :]))) for j in 1:size(Q, 1))
            push!(cs, @sprintf("%7.3f", best))
        end
        @printf("  %-8d %s\n", newk, join(cs, "   "))
    end
end

mkpath(outdir)
ufile = joinpath(outdir, "revision_U_NK5D.csv")
vfile = joinpath(outdir, "revision_V_KM5D.csv")
CSV.write(ufile, DataFrame(TH[:, ord], :auto))
CSV.write(vfile, DataFrame(PH[ord, :], :auto))
@printf("\nwrote %s  (%d x %d)\n", ufile, N, K)
@printf("wrote %s  (%d x %d)\n", vfile, K, M)
@printf("phi range across the reordered factors: %.4g .. %.4g  -- set the time plot's ylim\n",
        minimum(PH), maximum(PH))
@printf("  (the old notebook's ylims=(0, 2.75) is for the unnormalised theta and will clip)\n")
