# Control: run the same Geweke harness on the ORIGINAL Gaussian-prior STARMF
# (models/STARmodels/STARMF.jl) with matched dimensions and settings.
# If the reference sampler also "fails" at low thinning, the failures are an
# artifact of autocorrelation in the successive-conditional chain violating
# gewekepvalue's i.i.d. assumption — not a bug in the sampler under test.
#
# Usage: julia --project=. revision2_experiments/star_nonneg/control_geweke_starmf.jl [nsamples] [nthin]

include("../../../models/STARmodels/STARMF.jl")
using Random
using Statistics
using Printf

nsamples = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 2000
nthin = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 5

function run_geweke_starmf(g, g_inv, label; N=6, M=5, K=2, nsamples=2000, nthin=5)
    model = STARMF(N, M, K, 1.0, 1.0, g, g_inv)
    Random.seed!(42)
    f, b = gewekeTest(model, ["U_NK", "V_KM", "sigma2"],
                      nsamples=nsamples, nburnin=1000, nthin=nthin)

    funcs = [("mean", x -> mean(vec(x))), ("var", x -> var(vec(x))), ("entry11", x -> x[1, 1])]
    pvals = Float64[]
    names = String[]
    for key in ["U_NK", "V_KM", "sigma2"]
        if f[key][1] isa Number
            push!(pvals, gewekepvalue(Float64.(f[key]), Float64.(b[key])))
            push!(names, key)
            push!(pvals, gewekepvalue(log.(Float64.(f[key])), log.(Float64.(b[key]))))
            push!(names, "log($key)")
        else
            for (fname, func) in funcs
                push!(pvals, gewekepvalue([func(s) for s in f[key]],
                                          [func(s) for s in b[key]]))
                push!(names, "$fname($key)")
            end
        end
    end

    println("== $label (geweke, nthin=$nthin) ==")
    for (n, p) in zip(names, pvals)
        @printf("  %-14s p = %.4f\n", n, p)
    end
    minp = minimum(pvals)
    bonf = min(1.0, minp * length(pvals))
    @printf("  min p = %.4f, Bonferroni-adjusted = %.4f -> %s\n\n",
            minp, bonf, bonf > 0.05 ? "PASS" : "FAIL")
    return bonf > 0.05
end

run_geweke_starmf(identity, identity, "STARMF (reference) g = identity",
                  nsamples=nsamples, nthin=nthin)
