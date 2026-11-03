# Oracle-free diagnostic for the Section 6.3 identifiability claim: how much of the rotation
# orbit does each chain cover, and how much of the loading magnitude survives averaging?
# Uses NO ground truth -- the reference for every comparison is another DRAW.
#
# This is what the paper reports in place of a Procrustes-to-truth score (see PLAN.md,
# "Dropping rotation alignment"). Under Gaussian priors the posterior is exactly invariant
# under (theta, phi) -> (theta R, R' phi), which forces E[theta] = 0, so there is no factor
# estimate to align; this measures how far a finite run gets toward that zero.
#
# Result (319 cells = 4 DGPs x 8 models x 10 seeds, 2 chains x 3000 draws each):
#   non-negative priors   cancel 0.982 (min 0.951)   basis rotation median 2.8 deg, p90 5
#   STAR-G                cancel 0.549 (min 0.184)   basis rotation median 105 deg, p90 160
#
# Reads the design-A archive (cluster/results/samples), which is the one kept locally;
# the property is one of the invariance group, not of the DGP or the design.
#
# Usage: OPENBLAS_NUM_THREADS=1 julia --project=. revision2_experiments/star_nonneg/cluster/orbit_diagnostic.jl
#   cancel = ||mean_s theta_s|| / mean_s ||theta_s||   (1 = frame pinned, 0 = orbit averaged out)
#   rot    = rotation angle of the Procrustes map taking draw s onto the chain's FIRST draw
#            (reference is another draw, not the truth)
using JLD, LinearAlgebra, Statistics, Printf, CSV, DataFrames
SD = joinpath(@__DIR__, "results/samples")
OUT = joinpath(@__DIR__, "orbit_diagnostic.csv")

rows = DataFrame(dataset=String[], model=String[], seed=Int[], chain=Int[],
                 cancel=Float64[], rot_med=Float64[], rot_p90=Float64[], sub_med=Float64[])
files = sort(filter(f -> endswith(f, "_samples.jld"), readdir(SD)))
for (fi, f) in enumerate(files)
    stem = replace(f, "_samples.jld" => "")
    parts = split(stem, "_"); ds = parts[1]; seed = parse(Int, parts[end])
    m = join(parts[2:end-1], "_")
    local d
    try; d = JLD.load(joinpath(SD, f)); catch e; println("skip $stem"); continue; end
    U = d["U"]; nch = d["nchains"]; ns = d["nsamples"]; K = size(U, 3)
    for ch in 1:nch
        lo = (ch-1)*ns
        Us = [Float64.(U[lo+g, :, :]) for g in 1:ns]
        cancel = norm(mean(Us)) / mean(norm.(Us))
        U1 = Us[1]; Q1 = Matrix(qr(U1).Q)[:, 1:K]
        rots = Float64[]; subs = Float64[]
        for s in round.(Int, range(2, ns, length=100))
            F = svd(Us[s]' * U1); R = F.U * F.Vt
            push!(rots, rad2deg(acos(clamp((tr(R) - 1) / 2, -1, 1))))
            Qs = Matrix(qr(Us[s]).Q)[:, 1:K]
            push!(subs, rad2deg(acos(clamp(minimum(svd(Q1' * Qs).S), -1, 1))))
        end
        push!(rows, (ds, m, seed, ch, cancel, median(rots), quantile(rots, 0.9), median(subs)))
    end
    fi % 40 == 0 && (@printf("  %d/%d\n", fi, length(files)); flush(stdout))
end
CSV.write(OUT, rows)
println("wrote $(nrow(rows)) rows -> $OUT")
