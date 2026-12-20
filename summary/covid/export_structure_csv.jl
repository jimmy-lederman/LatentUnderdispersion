# Section 7.2 structure-figure inputs, from the eps = 0 grid.
#   julia --project=. summary/covid/export_structure_csv.jl [cell] [chain] [outdir]

using JLD, CSV, DataFrames, Statistics, Printf, LinearAlgebra

const ROOT = abspath(joinpath(@__DIR__, "..", ".."))
const GRID = joinpath(ROOT, "output/covid", get(ENV, "INFOGAINDIR", "infogain_eps0"))

cell   = length(ARGS) >= 1 ? ARGS[1] : "D0_mask101"
chain  = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
outdir = length(ARGS) >= 3 ? ARGS[3] :
         joinpath(ROOT, "figures/covid/structure/full_samples_usa")

cfile(c) = joinpath(GRID, cell, "summary_chain$(c).jld")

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
ord = sortperm([peakday(k) for k in 1:K])
println("\nfactors, reordered earliest-peak first:")
println("  new k   old k   peak (day)   centroid (day)   mass share   phi max")
for (newk, oldk) in enumerate(ord)
    @printf("  %5d   %5d   %10d   %14.1f   %10.3f   %10.4g\n",
            newk, oldk, peakday(oldk), centroid(oldk), share(oldk), maximum(PH[oldk, :]))
end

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
