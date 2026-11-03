# Export forward/backward sample sets from the Geweke and Schein
# joint-distribution tests for QQ plotting (see make_qq_plots.py).
#
# For each test x g-variant, writes two CSVs (forward.csv, backward.csv) with
# one column per scalar parameter (U_i_k, V_k_j, sigma2) to
# qq_plots/data/<test>_<variant>/.
#
# Geweke runs with heavy thinning (nthin=50): the successive-conditional
# chain is autocorrelated, which does not bias the marginal QQ comparison but
# makes it noisier; thinning keeps the effective resolution reasonable.
#
# Usage: julia --project=. .../export_qq_samples.jl [nsamples_geweke] [nsamples_schein]

include("../../../models/STARmodels/revision2/STARMFNN.jl")
using Random
using Printf
using DelimitedFiles

nsamples_geweke = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 2000
nsamples_schein = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4000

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

function tomatrix(samples)
    S = length(samples)
    X = zeros(S, N * K + K * M + 1)
    for s in 1:S
        X[s, 1:(N*K)] = vec(samples[s]["U_NK"])
        X[s, (N*K+1):(N*K+K*M)] = vec(samples[s]["V_KM"])
        X[s, end] = samples[s]["sigma2"]
    end
    return X
end

function writeset(dir, f, b)
    mkpath(dir)
    header = permutedims(colnames())
    fw = tomatrix([Dict("U_NK" => f["U_NK"][s], "V_KM" => f["V_KM"][s], "sigma2" => f["sigma2"][s]) for s in 1:length(f["sigma2"])])
    bw = tomatrix([Dict("U_NK" => b["U_NK"][s], "V_KM" => b["V_KM"][s], "sigma2" => b["sigma2"][s]) for s in 1:length(b["sigma2"])])
    open(joinpath(dir, "forward.csv"), "w") do io
        writedlm(io, header, ','); writedlm(io, fw, ',')
    end
    open(joinpath(dir, "backward.csv"), "w") do io
        writedlm(io, header, ','); writedlm(io, bw, ',')
    end
end

outroot = joinpath(@__DIR__, "qq_plots", "data")
variants = [(identity, identity, "identity"), (sqrt, x -> x^2, "sqrt")]

for (g, g_inv, vname) in variants
    model = STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, g, g_inv)

    Random.seed!(42)
    println("geweke $vname (nthin=50)...")
    f, b = gewekeTest(model, ["U_NK", "V_KM", "sigma2"],
                      nsamples=nsamples_geweke, nburnin=1000, nthin=50)
    writeset(joinpath(outroot, "geweke_$vname"), f, b)

    Random.seed!(43)
    println("schein $vname (nthin=50)...")
    f, b = scheinTest(model, ["U_NK", "V_KM", "sigma2"],
                      nsamples=nsamples_schein, nthin=50)
    writeset(joinpath(outroot, "schein_$vname"), f, b)
end
println("done")
