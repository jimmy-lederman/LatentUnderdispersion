# Diagnose whether the geweke-harness failures on V statistics are
# autocorrelation artifacts: compute the effective sample size of the
# successive-conditional chain's functionals and re-do the z-test with an
# autocorrelation-corrected (initial positive sequence) variance.
#
# Usage: julia --project=. .../diagnose_geweke_autocorr.jl [nsamples] [nthin]

include("../../../models/STARmodels/revision2/STARMFNN.jl")
using Random
using Statistics
using Printf

nsamples = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 2000
nthin = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 5

# initial positive sequence estimator of the autocorrelation time
function ess_ips(x)
    n = length(x)
    xc = x .- mean(x)
    v0 = mean(xc .^ 2)
    if v0 == 0
        return n
    end
    rho = Float64[]
    for lag in 1:(n ÷ 3)
        push!(rho, mean(xc[1:(n-lag)] .* xc[(1+lag):n]) / v0)
    end
    tau = 1.0
    k = 1
    while k + 1 <= length(rho)
        pair = rho[k] + rho[k+1]
        if pair < 0
            break
        end
        tau += 2 * pair
        k += 2
    end
    return n / tau
end

model = STARMFNN(6, 5, 2, 1.0, 1.0, 0.01, 1.0, 1.0, identity, identity)
Random.seed!(42)
f, b = gewekeTest(model, ["U_NK", "V_KM", "sigma2"],
                  nsamples=nsamples, nburnin=1000, nthin=nthin)

funcs = [
    ("mean(V_KM)", s -> mean(vec(s["V_KM"] isa Matrix ? s["V_KM"] : s["V_KM"]))),
]

println("== autocorrelation diagnosis (nthin=$nthin, n=$nsamples) ==")
for (name, key, func) in [("mean(V_KM)", "V_KM", x -> mean(vec(x))),
                          ("V[1,1]", "V_KM", x -> x[1, 1]),
                          ("var(U_NK)", "U_NK", x -> var(vec(x))),
                          ("sigma2->log", "sigma2", x -> log(x))]
    xf = Float64[func(s) for s in f[key]]
    xb = Float64[func(s) for s in b[key]]
    essb = ess_ips(xb)
    # naive z-test (what gewekepvalue does; forward samples are iid)
    senaive = sqrt(var(xf) / length(xf) + var(xb) / length(xb))
    # corrected: replace backward sample size with its ESS
    secorr = sqrt(var(xf) / length(xf) + var(xb) / essb)
    z_naive = (mean(xf) - mean(xb)) / senaive
    z_corr = (mean(xf) - mean(xb)) / secorr
    p_naive = 2 * (1 - cdf(Normal(0, 1), abs(z_naive)))
    p_corr = 2 * (1 - cdf(Normal(0, 1), abs(z_corr)))
    @printf("  %-12s ESS(backward) = %7.1f / %d   p_naive = %.4f   p_corrected = %.4f\n",
            name, essb, length(xb), p_naive, p_corr)
end
