# Controls for interpreting the geweke QQ wobbles:
#  1. geweke500_identity — STAR-NN geweke run with extreme thinning
#     (nthin=500). If the QQ deviations at nthin=50 are autocorrelation noise
#     they must shrink as ESS approaches the nominal sample size; a genuine
#     kernel bias would persist unchanged.
#  2. gewekeref_identity — the ORIGINAL Gaussian-prior STARMF under the same
#     harness at nthin=50. A presumed-correct reference showing the same
#     wobble magnitude confirms the artifact interpretation.
#
# Output CSVs go to qq_plots/data/<name>/ and are picked up automatically by
# make_qq_plots.py.
#
# Usage: julia --project=. .../export_qq_controls.jl

include("../../../models/STARmodels/revision2/STARMFNN.jl")
include("../../../models/STARmodels/STARMF.jl")
using Random
using DelimitedFiles

const N, M, K = 6, 5, 2

function colnames()
    names = String[]
    for k in 1:K, i in 1:N
        push!(names, "U_$(i)_$(k)")
    end
    for j in 1:M, k in 1:K
        push!(names, "V_$(k)_$(j)")
    end
    push!(names, "sigma2")
    return names
end

function tomatrix(U_list, V_list, s2_list)
    S = length(s2_list)
    X = zeros(S, N * K + K * M + 1)
    for s in 1:S
        X[s, 1:(N*K)] = vec(U_list[s])
        X[s, (N*K+1):(N*K+K*M)] = vec(V_list[s])
        X[s, end] = s2_list[s]
    end
    return X
end

function writeset(dir, f, b)
    mkpath(dir)
    header = permutedims(colnames())
    fw = tomatrix(f["U_NK"], f["V_KM"], f["sigma2"])
    bw = tomatrix(b["U_NK"], b["V_KM"], b["sigma2"])
    open(joinpath(dir, "forward.csv"), "w") do io
        writedlm(io, header, ','); writedlm(io, fw, ',')
    end
    open(joinpath(dir, "backward.csv"), "w") do io
        writedlm(io, header, ','); writedlm(io, bw, ',')
    end
end

outroot = joinpath(@__DIR__, "qq_plots", "data")

println("control 1: STAR-NN geweke, nthin=500...")
model = STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity)
Random.seed!(42)
f, b = gewekeTest(model, ["U_NK", "V_KM", "sigma2"],
                  nsamples=1000, nburnin=1000, nthin=500)
writeset(joinpath(outroot, "geweke500_identity"), f, b)

println("control 2: reference Gaussian STARMF geweke, nthin=50...")
modelref = STARMF(N, M, K, 1.0, 1.0, identity, identity)
Random.seed!(42)
f, b = gewekeTest(modelref, ["U_NK", "V_KM", "sigma2"],
                  nsamples=2000, nburnin=1000, nthin=50)
writeset(joinpath(outroot, "gewekeref_identity"), f, b)
println("done")
