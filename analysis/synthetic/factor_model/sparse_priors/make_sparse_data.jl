# Appendix D.3: the sparse-factor DGP for the non-conjugacy experiment.

using Random, Distributions, Printf, CSV, DataFrames, SpecialFunctions, Statistics

const N, M, K = 20, 20, 3
# Overridable from the environment so the sparsity level can be calibrated
# without editing the file: NU, A_HI, A_LO, C_HI, C_LO, RATE.
env(k, d) = parse(Float64, get(ENV, k, string(d)))
const NU = env("NU", 2.0)               # CMP exponent; > 1 is underdispersed
const SU = Int(env("SU", 4))            # active rows per factor
const A_ON, A_OFF = env("A_ON", 1.0), env("A_OFF", 0.002)
const C_HI, C_LO = env("C_HI", 5.0), env("C_LO", 0.5)     # gamma shape in/out
const RATE = env("RATE", 0.045)         # gamma rate; matches the dense data's mu level
const PREFIX = get(ENV, "PREFIX", "SparseCMP")

blockof(i, n, k) = min(k, div((i - 1) * k, n) + 1)

"Exact draw from CMP(lambda, nu) by inverse CDF on an adaptive support."
function rand_cmp(rng, lambda, nu)
    lambda <= 0 && return 0
    ymax = max(50, ceil(Int, 12 * lambda^(1 / nu)))
    lp = [y * log(lambda) - nu * loggamma(y + 1.0) for y in 0:ymax]
    lp .-= maximum(lp)
    p = exp.(lp); p ./= sum(p)
    u, c = rand(rng), 0.0
    for y in 0:ymax
        c += p[y + 1]
        u <= c && return y
    end
    return ymax
end

"One replicate: loadings, weights and counts from a single seed."
function gen(seed)
    rng = MersenneTwister(seed)
    U = zeros(N, K); V = zeros(K, M)
    support = Dict{Int,Vector{Int}}()
    for k in 1:K
        inblock = [i for i in 1:N if blockof(i, N, K) == k]
        support[k] = sort(shuffle(rng, inblock)[1:min(SU, length(inblock))])
        U[:, k] = rand(rng, Dirichlet([i in support[k] ? A_ON : A_OFF for i in 1:N]))
        for j in 1:M
            V[k, j] = rand(rng, Gamma(blockof(j, M, K) == k ? C_HI : C_LO, 1 / RATE))
        end
    end
    Mu = U * V
    Y = [rand_cmp(rng, Mu[i, j], NU) for i in 1:N, j in 1:M]
    return U, V, Mu, Y, support
end

seeds = isempty(ARGS) ? collect(1:25) : parse.(Int, ARGS)

d = joinpath(@__DIR__, "..", "..", "..", "..", "output", "synthetic", "factor_model", "sparse_priors", "data")
write_out = get(ENV, "WRITE", "0") == "1"
write_out && mkpath(d)
wr(path, A) = CSV.write(path, DataFrame(hcat(string.(1:size(A, 1)), A),
                                        ["", ["V$(j)" for j in 1:size(A, 2)]...]))

@printf("%s | SU=%d a_on=%.2f a_off=%.3f c=(%.2f,%.2f) rate=%.3f nu=%.1f | %d replicate(s)\n",
        PREFIX, SU, A_ON, A_OFF, C_HI, C_LO, RATE, NU, length(seeds))
ymeans = Float64[]; yzeros = Float64[]; vmr = Float64[]
for seed in seeds
    U, V, Mu, Y, support = gen(seed)
    push!(ymeans, mean(Y)); push!(yzeros, 100 * mean(Y .== 0))
    push!(vmr, var(Y) / mean(Y))
    @printf("  seed %3d | mu mean %6.2f | Y mean %5.2f var/mean %5.2f max %4d zeros %4.1f%% | U<0.01 %4.1f%%\n",
            seed, mean(Mu), mean(Y), var(Y) / mean(Y), maximum(Y),
            100 * mean(Y .== 0), 100 * mean(U .< 0.01))
    if write_out
        wr(joinpath(d, "$(PREFIX)_Y_$(seed).csv"), Y)
        wr(joinpath(d, "$(PREFIX)_U_NK_$(seed).csv"), permutedims(U))
        wr(joinpath(d, "$(PREFIX)_V_KM_$(seed).csv"), V)
    end
end
@printf("across replicates: Y mean %.2f (%.2f-%.2f), zeros %.1f%% (%.1f-%.1f), var/mean %.2f\n",
        mean(ymeans), minimum(ymeans), maximum(ymeans),
        mean(yzeros), minimum(yzeros), maximum(yzeros), mean(vmr))
write_out && println("wrote data/$(PREFIX)_{Y,U_NK,V_KM}_<seed>.csv for $(length(seeds)) seeds")
