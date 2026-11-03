# Schein-style joint-distribution validation of the STAR-NN Gibbs sampler.
#
# Unlike the successive-conditional Geweke chain (which is autocorrelated,
# invalidating the i.i.d. z-test in gewekepvalue), scheinTest draws a fresh
# (data, state) pair from the joint for every replicate and then applies
# nthin Gibbs transitions with data held fixed. A valid kernel leaves the
# joint invariant, so backward samples are i.i.d. from the same distribution
# as forward samples and the z-test applies.
#
# Usage: julia --project=. revision2_experiments/star_nonneg/validate_schein.jl [nsamples] [nthin]

include("../../../models/STARmodels/revision2/STARMFNN.jl")
using Random
using Statistics
using Printf

nsamples = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3000
nthin = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 10

function run_schein(g, g_inv, label; N=6, M=5, K=2, nsamples=3000, nthin=10)
    model = STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, g, g_inv)
    Random.seed!(42)
    f, b = scheinTest(model, ["U_NK", "V_KM", "sigma2"],
                      nsamples=nsamples, nthin=nthin)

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

    println("== $label (schein, nthin=$nthin) ==")
    for (n, p) in zip(names, pvals)
        @printf("  %-14s p = %.4f\n", n, p)
    end
    minp = minimum(pvals)
    bonf = min(1.0, minp * length(pvals))
    @printf("  min p = %.4f, Bonferroni-adjusted = %.4f -> %s\n\n",
            minp, bonf, bonf > 0.05 ? "PASS" : "FAIL")
    return bonf > 0.05
end

ok1 = run_schein(identity, identity, "STAR-NN g = identity", nsamples=nsamples, nthin=nthin)
ok2 = run_schein(sqrt, x -> x^2, "STAR-NN g = sqrt", nsamples=nsamples, nthin=nthin)

if ok1 && ok2
    println("ALL SCHEIN TESTS PASS")
else
    println("SCHEIN TEST FAILURE — sampler has a bug")
    exit(1)
end
