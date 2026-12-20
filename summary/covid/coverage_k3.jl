# Posterior predictive COVERAGE and INTERVAL WIDTH for Section 7.2, at K=3.
#
#   julia --project=<repo> coverage_k3.jl <griddir> <repo>
#
# The COVID analogue of summarize_flights.jl's coverage_report(), and deliberately the same
# convention, so the two case studies quote the same quantity:
#
#   * the interval is over the POSTERIOR PREDICTIVE, not the posterior of mu;
#   * 95% means the 2.5 and 97.5 percentiles of the pooled draws;
#   * coverage is the share of HELD-OUT OBSERVATIONS inside, width is the mean interval
#     length in the data's own units (cases);
#   * both are averaged over the five train-test splits (masks 101-105), which is what
#     "on average across all train-test splits" means in Section 7.1's sentence.
#
# Flights has to re-sample the predictive because only mu_k and D_k are stored. Here it is
# already on disk: runcovid.jl writes `fc`, a (counties x horizon) matrix of posterior
# predictive COUNTS per stored sweep, so this just pools over draws and chains.
#
# The 90% (5-95%) interval is reported too, because that is the band the forecast figure
# draws; quoting 95% coverage beside a figure showing 5-95% bars would not line up.

using JLD, Statistics, Printf, CSV, DataFrames

GRID  = ARGS[1]
ROOT  = length(ARGS) >= 2 ? ARGS[2] : abspath(@__DIR__)
MASKS = [101, 102, 103, 104, 105]
ARMS  = [(0, "MedPois, D_it inferred"), (1, "Poisson, D_it = 1")]

raw  = Matrix(CSV.read(joinpath(ROOT, "data/covid/usafull_final.csv"), DataFrame))
Ydat = raw[2:end, 5:end]
Mdat = size(Ydat, 2)

function cell(d, m)
    dir = joinpath(GRID, "D$(d)_mask$(m)")
    isdir(dir) || return String[]
    sort(filter(f -> occursin(r"(summary|diag)_chain\d+\.jld$", f), readdir(dir; join=true)))
end

# pooled posterior predictive draws for one cell: (counties x horizon x draws)
function pooled(files)
    fcs, cty, H = Vector{Matrix{Int32}}[], Int[], 0
    for f in files
        r = load(f)
        keep = findall(>(r["burnin"]), r["hosw"])
        isempty(r["fc"]) && error("no forecast draws in $f")
        push!(fcs, r["fc"][keep])
        cty = r["fc_counties"]; H = size(r["fc"][1], 2)
    end
    (fcs = fcs, cty = cty, H = H, ndraw = sum(length, fcs))
end

function arm_report(d, label)
    c95, w95, c90, w90, ncell = Float64[], Float64[], Float64[], Float64[], Int[]
    for m in MASKS
        fs = cell(d, m)
        if length(fs) < 4
            @printf("  mask %d: only %d chains, SKIPPED\n", m, length(fs)); continue
        end
        p = pooled(fs)
        in95 = in90 = 0; sw95 = sw90 = 0.0; n = 0
        buf = Vector{Float64}(undef, p.ndraw)
        for (pos, gi) in enumerate(p.cty), h in 1:p.H
            k = 0
            for chain in p.fcs, Mx in chain
                k += 1; buf[k] = Float64(Mx[pos, h])
            end
            q = quantile(buf, [0.025, 0.05, 0.95, 0.975])
            y = Float64(Ydat[gi, Mdat - p.H + h])
            in95 += (q[1] <= y <= q[4]); sw95 += q[4] - q[1]
            in90 += (q[2] <= y <= q[3]); sw90 += q[3] - q[2]
            n += 1
        end
        push!(c95, 100in95/n); push!(w95, sw95/n)
        push!(c90, 100in90/n); push!(w90, sw90/n); push!(ncell, n)
        @printf("  mask %3d: %6d held-out cells, %5d draws | 95%%: %5.1f%% cover, width %7.1f | 90%%: %5.1f%% cover, width %7.1f\n",
                m, n, p.ndraw, 100in95/n, sw95/n, 100in90/n, sw90/n)
    end
    isempty(c95) && return nothing
    @printf("  %-24s MEAN over %d splits | 95%%: %5.1f%% cover, width %7.1f | 90%%: %5.1f%% cover, width %7.1f\n",
            label, length(c95), mean(c95), mean(w95), mean(c90), mean(w90))
    (lab = label, n = sum(ncell), c95 = mean(c95), w95 = mean(w95),
     c90 = mean(c90), w90 = mean(w90), splits = length(c95))
end

println("POSTERIOR PREDICTIVE COVERAGE, K=3  (grid: $GRID)")
println("="^118)
out = []
for (d, lab) in ARMS
    println("\nD = $d  --  $lab")
    r = arm_report(d, lab); r === nothing || push!(out, r)
end

println("\n" * "="^118)
@printf("%-26s %8s %10s %12s %10s %12s\n", "model", "splits", "cover95", "width95", "cover90", "width90")
for r in out
    @printf("%-26s %8d %9.1f%% %12.1f %9.1f%% %12.1f\n", r.lab, r.splits, r.c95, r.w95, r.c90, r.w90)
end
if length(out) == 2
    @printf("\nwidth ratio Poisson/inferred: %.2fx at 95%%, %.2fx at 90%%\n",
            out[2].w95/out[1].w95, out[2].w90/out[1].w90)
    @printf("held-out observations per split: %d  (total %d across splits)\n",
            div(out[1].n, out[1].splits), out[1].n)
end
