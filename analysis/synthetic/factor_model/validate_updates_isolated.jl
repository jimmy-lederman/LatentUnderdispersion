# Per-update joint-invariance tests for the STAR-NN Gibbs sampler.
#
# For each target update (U, V, sigma2), draw a fresh (data, state) pair from
# the joint, then apply nthin iterations of [Z update + target update] with
# the other parameters held at their joint-draw values. Any composition of
# valid conditional updates leaves the joint invariant, so the evolved target
# parameter must still be marginally distributed as under the prior.
#
# The forward comparison set is drawn INDEPENDENTLY (separate forward_sample
# calls), so the two-sample tests are exact i.i.d. tests with full power —
# unlike the paired schein construction and the autocorrelated geweke chain.
#
# Usage: julia --project=. .../validate_updates_isolated.jl [nsamples] [nthin]

include("../../../models/STARmodels/revision2/STARMFNN.jl")
using Random
using Statistics
using Printf

nsamples = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3000
nthin = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 30

# asymptotic two-sample Kolmogorov-Smirnov p-value
function ks_pvalue(x, y)
    n1, n2 = length(x), length(y)
    xs = sort(x); ys = sort(y)
    i = j = 1
    d = 0.0
    while i <= n1 && j <= n2
        if xs[i] <= ys[j]
            i += 1
        else
            j += 1
        end
        d = max(d, abs((i - 1) / n1 - (j - 1) / n2))
    end
    lam = (sqrt(n1 * n2 / (n1 + n2)) + 0.12 + 0.11 / sqrt(n1 * n2 / (n1 + n2))) * d
    p = 2 * sum((-1)^(k - 1) * exp(-2 * k^2 * lam^2) for k in 1:100)
    return clamp(p, 0.0, 1.0)
end

function isolated_test(target::Symbol, g, g_inv, label; N=6, M=5, K=2,
                       nsamples=3000, nthin=30)
    model = STARMFNN(N, M, K, 1.0, 1.0, 0.01, 1.0, 1.0, g, g_inv)
    Random.seed!(7)

    fU = zeros(nsamples, N, K); fV = zeros(nsamples, K, M); fs2 = zeros(nsamples)
    bU = zeros(nsamples, N, K); bV = zeros(nsamples, K, M); bs2 = zeros(nsamples)

    for r in 1:nsamples
        # independent forward set
        ~, stateF = forward_sample(model)
        fU[r, :, :] = stateF["U_NK"]; fV[r, :, :] = stateF["V_KM"]; fs2[r] = stateF["sigma2"]

        # separate joint draw evolved under [Z + target] updates
        data, state = forward_sample(model)
        Y_NM = copy(data["Y_NM"])
        U_NK = copy(state["U_NK"]); V_KM = copy(state["V_KM"]); sigma2 = state["sigma2"]
        Mu_NM = U_NK * V_KM
        Z_NM = zeros(N, M)
        for it in 1:nthin
            update_Z!(model, Y_NM, Z_NM, Mu_NM, sigma2, nothing)
            if target == :U
                update_U!(model, U_NK, V_KM, Z_NM, Mu_NM, sigma2)
            elseif target == :V
                update_V!(model, U_NK, V_KM, Z_NM, Mu_NM, sigma2)
            elseif target == :sigma2
                sigma2 = update_sigma2(model, Z_NM, Mu_NM)
            end
        end
        bU[r, :, :] = U_NK; bV[r, :, :] = V_KM; bs2[r] = sigma2
    end

    tests = []
    if target == :U
        for i in [1, N], k in [1, K]
            push!(tests, ("U[$i,$k]", fU[:, i, k], bU[:, i, k]))
        end
        push!(tests, ("var(U)", [var(vec(fU[r, :, :])) for r in 1:nsamples],
                                [var(vec(bU[r, :, :])) for r in 1:nsamples]))
    elseif target == :V
        for k in [1, K], j in [1, M]
            push!(tests, ("V[$k,$j]", fV[:, k, j], bV[:, k, j]))
        end
        push!(tests, ("mean(V)", [mean(vec(fV[r, :, :])) for r in 1:nsamples],
                                 [mean(vec(bV[r, :, :])) for r in 1:nsamples]))
    else
        push!(tests, ("sigma2", fs2, bs2))
        push!(tests, ("log(sigma2)", log.(fs2), log.(bs2)))
    end

    println("== isolated $target update — $label (nthin=$nthin, n=$nsamples) ==")
    pvals = Float64[]
    for (name, xf, xb) in tests
        p = ks_pvalue(xf, xb)
        push!(pvals, p)
        @printf("  KS %-12s p = %.4f   (means: fwd %.3f vs bwd %.3f)\n",
                name, p, mean(xf), mean(xb))
    end
    bonf = min(1.0, minimum(pvals) * length(pvals))
    @printf("  min p = %.4f, Bonferroni-adjusted = %.4f -> %s\n\n",
            minimum(pvals), bonf, bonf > 0.05 ? "PASS" : "FAIL")
    return bonf > 0.05
end

allok = true
for (g, g_inv, label) in [(identity, identity, "g = identity"), (sqrt, x -> x^2, "g = sqrt")]
    for target in [:U, :V, :sigma2]
        global allok &= isolated_test(target, g, g_inv, label, nsamples=nsamples, nthin=nthin)
    end
end

println(allok ? "ALL ISOLATED UPDATE TESTS PASS" : "ISOLATED UPDATE TEST FAILURE")
exit(allok ? 0 : 1)
