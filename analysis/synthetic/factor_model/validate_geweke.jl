# Geweke joint-distribution validation of the STAR-NN Gibbs sampler
# (models/STARmodels/revision2/STARMFNN.jl).
#
# Compares moments of prior forward samples against samples from the
# successive-conditional simulator (Geweke 2004) via the gewekeTest harness
# in helper/MatrixMF.jl. If the backward_sample updates are correct, both
# sets target the same joint distribution and all p-values should look
# uniform; we report the Bonferroni-adjusted minimum.
#
# Usage: julia --project=. revision2_experiments/star_nonneg/validate_geweke.jl [nsamples] [nthin]
#
# NOTE: the successive-conditional chain is autocorrelated, and gewekepvalue
# assumes i.i.d. samples — use a large nthin (e.g. 50) or the p-values will
# reject spuriously. validate_schein.jl is the i.i.d.-valid test.

include("../../../models/STARmodels/revision2/STARMFNN.jl")
using Random
using Statistics
using Printf

nsamples = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 2000
nthin = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 5

function run_geweke(g, g_inv, label; N=6, M=5, K=2, nsamples=2000, nthin=5)
    model = STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, g, g_inv)
    Random.seed!(42)
    f, b = gewekeTest(model, ["U_NK", "V_KM", "sigma2"],
                      nsamples=nsamples, nburnin=1000, nthin=nthin)

    # note: mean(U_NK) is deterministic (simplex columns), so use dispersion
    # and pointwise functionals for U
    funcs = Dict(
        "U_NK" => [("var", x -> var(vec(x))), ("max", maximum), ("entry11", x -> x[1, 1])],
        "V_KM" => [("mean", x -> mean(vec(x))), ("var", x -> var(vec(x))), ("entry11", x -> x[1, 1])],
    )
    pvals = Float64[]
    names = String[]
    for key in ["U_NK", "V_KM", "sigma2"]
        if f[key][1] isa Number
            push!(pvals, gewekepvalue(Float64.(f[key]), Float64.(b[key])))
            push!(names, key)
            # also test the log for the heavy-tailed sigma2
            push!(pvals, gewekepvalue(log.(Float64.(f[key])), log.(Float64.(b[key]))))
            push!(names, "log($key)")
        else
            for (fname, func) in funcs[key]
                push!(pvals, gewekepvalue([func(s) for s in f[key]],
                                          [func(s) for s in b[key]]))
                push!(names, "$fname($key)")
            end
        end
    end

    println("== $label ==")
    for (n, p) in zip(names, pvals)
        @printf("  %-14s p = %.4f\n", n, p)
    end
    minp = minimum(pvals)
    bonf = minp * length(pvals)
    @printf("  min p = %.4f, Bonferroni-adjusted = %.4f -> %s\n\n",
            minp, bonf, bonf > 0.05 ? "PASS" : "FAIL")
    return bonf > 0.05
end

ok1 = run_geweke(identity, identity, "STAR-NN g = identity", nsamples=nsamples, nthin=nthin)
ok2 = run_geweke(sqrt, x -> x^2, "STAR-NN g = sqrt", nsamples=nsamples, nthin=nthin)

if ok1 && ok2
    println("ALL GEWEKE TESTS PASS")
else
    println("GEWEKE TEST FAILURE — sampler has a bug")
    exit(1)
end
