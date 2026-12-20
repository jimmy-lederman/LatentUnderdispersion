# Where the Section 7.2 under-coverage comes from: coverage by FORECAST HORIZON, by
# COUNTY SIZE, and by MISS DIRECTION.
#
#   julia --project=<repo> coverage_breakdown.jl <griddir> <repo> [outcsv]
#
# coverage_k3.jl measured the headline: at K=3 the inferred-D arm covers 88.6% of held-out
# county-days at a nominal 95%, against 96.8% for the Poisson. That one number cannot
# distinguish three very different stories, and the section needs a different sentence for
# each:
#
#   1. intervals fine at h=1 and degrading with the horizon  -> a forecasting statement
#   2. intervals uniformly narrow at every h                 -> a calibration statement
#   3. failure concentrated in large counties                -> a statement about where
#      the model is usable, and a warning that Figure 9's nine small counties are not
#      representative
#
# Miss direction separates "intervals too narrow" from "forecast biased low". The December
# surge is the obvious suspect: if the model under-predicts growth, misses pile up ABOVE
# the upper bound rather than splitting evenly.
#
# Conventions are inherited from coverage_k3.jl unchanged: posterior predictive, 2.5/97.5
# percentiles, coverage over held-out observations, averaged over the five splits.

using JLD, Statistics, Printf, CSV, DataFrames

GRID   = ARGS[1]
ROOT   = length(ARGS) >= 2 ? ARGS[2] : abspath(@__DIR__)
OUTCSV = length(ARGS) >= 3 ? ARGS[3] : ""
MASKS  = [101, 102, 103, 104, 105]
ARMS   = [(0, "inferred"), (1, "poisson_D1")]

raw  = Matrix(CSV.read(joinpath(ROOT, "data/covid/usafull_final.csv"), DataFrame))
Ydat = raw[2:end, 5:end]
Mdat = size(Ydat, 2)
const H = 10
ORIGIN = Mdat - H                       # the last OBSERVED day; predict_x starts here

# Size buckets on the cumulative count at the forecast origin, cut on quantiles of ALL
# counties (not per mask) so a bucket means the same thing in every split.
sizes_all = Float64.(Ydat[:, ORIGIN])
EDGES = quantile(sizes_all, [0.2, 0.4, 0.6, 0.8])
bucket(y) = y <= EDGES[1] ? 1 : y <= EDGES[2] ? 2 : y <= EDGES[3] ? 3 : y <= EDGES[4] ? 4 : 5
BLAB = ["Q1 smallest", "Q2", "Q3", "Q4", "Q5 largest"]
@printf("county-size quintile edges at the forecast origin (cumulative cases): %s\n",
        join(round.(Int, EDGES), ", "))
@printf("quintile ranges: <=%d | <=%d | <=%d | <=%d | >%d\n\n",
        round.(Int, EDGES)..., round(Int, EDGES[4]))

function cellfiles(d, m)
    dir = joinpath(GRID, "D$(d)_mask$(m)")
    isdir(dir) || return String[]
    sort(filter(f -> occursin(r"(summary|diag)_chain\d+\.jld$", f), readdir(dir; join=true)))
end

rows = DataFrame(arm=String[], cut=String[], level=String[], cover=Float64[],
                 width=Float64[], above=Float64[], below=Float64[], n=Int[])

for (d, arm) in ARMS
    # accumulators: [split][level] -> (inside, above, below, width, n)
    hz  = [zeros(Float64, H, 5) for _ in MASKS]      # cols: in, above, below, width, n
    sz  = [zeros(Float64, 5, 5) for _ in MASKS]
    have = Int[]
    for (mi, m) in enumerate(MASKS)
        fs = cellfiles(d, m)
        length(fs) < 4 && (@printf("arm %s mask %d: %d chains, SKIPPED\n", arm, m, length(fs)); continue)
        push!(have, mi)
        fcs, cty = Vector{Matrix{Int32}}[], Int[]
        for f in fs
            r = load(f)
            push!(fcs, r["fc"][findall(>(r["burnin"]), r["hosw"])])
            cty = r["fc_counties"]
        end
        nd = sum(length, fcs); buf = Vector{Float64}(undef, nd)
        for (pos, gi) in enumerate(cty)
            b = bucket(Float64(Ydat[gi, ORIGIN]))
            for h in 1:H
                k = 0
                for ch in fcs, Mx in ch; k += 1; buf[k] = Float64(Mx[pos, h]); end
                q  = quantile(buf, [0.025, 0.975])
                y  = Float64(Ydat[gi, ORIGIN + h])
                ins = (q[1] <= y <= q[2]); ab = y > q[2]; be = y < q[1]; w = q[2] - q[1]
                for (A, i) in ((hz[mi], h), (sz[mi], b))
                    A[i,1] += ins; A[i,2] += ab; A[i,3] += be; A[i,4] += w; A[i,5] += 1
                end
            end
        end
        @printf("arm %-10s mask %d done (%d counties, %d draws)\n", arm, m, length(cty), nd)
    end
    isempty(have) && continue
    # average the RATES over splits, as the headline number does
    for (A, lab, labs) in ((hz, "horizon", ["h=$h" for h in 1:H]), (sz, "size", BLAB))
        for i in eachindex(labs)
            cov = mean(100A[mi][i,1]/A[mi][i,5] for mi in have)
            ab  = mean(100A[mi][i,2]/A[mi][i,5] for mi in have)
            be  = mean(100A[mi][i,3]/A[mi][i,5] for mi in have)
            wd  = mean(A[mi][i,4]/A[mi][i,5] for mi in have)
            n   = round(Int, sum(A[mi][i,5] for mi in have))
            push!(rows, (arm, lab, labs[i], cov, wd, ab, be, n))
        end
    end
end

for cut in ("horizon", "size")
    println("\n" * "="^104)
    println(cut == "horizon" ? "COVERAGE BY FORECAST HORIZON (nominal 95%)" :
                               "COVERAGE BY COUNTY SIZE AT THE FORECAST ORIGIN (nominal 95%)")
    @printf("%-14s %10s %10s %10s %10s %12s %10s\n",
            cut, "arm", "cover", "miss hi", "miss lo", "width", "n")
    for r in eachrow(rows[rows.cut .== cut, :])
        @printf("%-14s %10s %9.1f%% %9.1f%% %9.1f%% %12.1f %10d\n",
                r.level, r.arm, r.cover, r.above, r.below, r.width, r.n)
    end
end

if !isempty(OUTCSV)
    CSV.write(OUTCSV, rows); println("\nwrote $OUTCSV")
end
