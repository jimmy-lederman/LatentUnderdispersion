# Heavy-thinning Geweke export: nthin=2000, nsamples=2000 (4M transitions per
# model) for STAR-NN and the reference Gaussian STARMF, identity transform.
# At this thinning the successive-conditional chain's samples are close to
# independent, so the PP curves should sit on the diagonal if (and only if)
# the kernel is correct — with the reference sampler as the paired control.
#
# Writes qq_plots/data/geweke2000_identity/ and .../geweke2000ref_identity/.
#
# Usage: julia --project=. .../export_qq_geweke_heavy.jl [nsamples] [nthin]

include("../../../models/STARmodels/revision2/STARMFNN.jl")
include("../../../models/STARmodels/STARMF.jl")
using Random
using DelimitedFiles

nsamples = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 2000
nthin = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 2000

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

println("STAR-NN geweke, nsamples=$nsamples, nthin=$nthin..."); flush(stdout)
model = STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity)
Random.seed!(42)
t = @elapsed begin
    f, b = gewekeTest(model, ["U_NK", "V_KM", "sigma2"],
                      nsamples=nsamples, nburnin=1000, nthin=nthin)
end
writeset(joinpath(outroot, "geweke2000_identity"), f, b)
println("STAR-NN done in $(round(t/60, digits=1)) min"); flush(stdout)

println("reference STARMF geweke, nsamples=$nsamples, nthin=$nthin..."); flush(stdout)
modelref = STARMF(N, M, K, 1.0, 1.0, identity, identity)
Random.seed!(42)
t = @elapsed begin
    f, b = gewekeTest(modelref, ["U_NK", "V_KM", "sigma2"],
                      nsamples=nsamples, nburnin=1000, nthin=nthin)
end
writeset(joinpath(outroot, "geweke2000ref_identity"), f, b)
println("reference done in $(round(t/60, digits=1)) min"); flush(stdout)
