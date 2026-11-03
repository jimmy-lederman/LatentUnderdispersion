# Like-for-like eps=0.5 vs eps=0 on ONE arm/mask, pooling the SAME chains in both grids.
# Pools exactly as summarize_covid does: per cell, logsumexp over draws within a chain, then
# logsumexp over chains, then average over cells. Each grid uses ITS OWN burn-in, because the
# comparison of interest is each configuration as it will actually be reported.
using JLD, Printf, Statistics, LogExpFunctions
ROOT = "/net/projects/schein-lab/jimmy/LatentUnderdispersion"
cell, chains = ARGS[1], parse.(Int, split(ARGS[2], ","))

function pooled_rate(dir, cell, chains)
    percell = Vector{Vector{Float64}}()
    meta = String[]
    for c in chains
        f = joinpath(ROOT, "output/covid", dir, cell, "summary_chain$c.jld")
        isfile(f) || (push!(meta, "chain$c MISSING"); continue)
        r = load(f)
        hoc, hosw, bi = r["hoc"], r["hosw"], r["burnin"]
        keep = findall(>(bi), hosw)
        isempty(keep) && (push!(meta, "chain$c no draws past burnin"); continue)
        H = length(hoc[keep[1]])
        lp = Vector{Float64}(undef, H)
        for h in 1:H
            v = Float64[hoc[k][h] for k in keep]
            lp[h] = logsumexp(v) - log(length(v))
        end
        push!(percell, lp)
        push!(meta, @sprintf("chain%d: %d draws past burnin %d (nsweeps %d, eps %.2f)",
                             c, length(keep), bi, r["nsweeps"], r["eps_fixed"]))
    end
    isempty(percell) && return (NaN, 0, meta)
    H = length(percell[1])
    pooled = [logsumexp([p[h] for p in percell]) - log(length(percell)) for h in 1:H]
    return (mean(pooled), length(percell), meta)
end

@printf("cell = %s   chains = %s\n\n", cell, join(chains, ","))
res = Dict{String,Float64}()
for (label, dir) in [("eps = 0.5", "infogain"), ("eps = 0  ", "infogain_eps0")]
    r, n, meta = pooled_rate(dir, cell, chains)
    @printf("%s  (%s)\n", label, dir)
    for m in meta; println("    ", m); end
    @printf("    pooled over %d chains: %.4f\n\n", n, r)
    res[label] = r
end
if all(!isnan, values(res))
    @printf("DIFFERENCE (eps=0 minus eps=0.5): %+.4f nats\n", res["eps = 0  "] - res["eps = 0.5"])
    println("Negative = removing eps costs held-out density on this cell.")
end
