# The Section 7.1 flights model: median-of-D_k Poisson with a hierarchical route mean.
#
#   Y_i      ~ MedPois(mu_route[i], D_route[i])
#   mu_k | b ~ Gamma(a, rate b)      a FIXED at 1
#   b        ~ Gamma(a0, rate b0)    conjugate
#   D_k      ~ OddBinomial(Dmax, p), p ~ Beta(alpha, beta)
#
# The hierarchical prior on mu_k answers referee comment 2(a) ("did the authors consider a
# hierarchical model for mu_k across routes?"): the population rate b is learned from all R
# routes, so routes share information through it. The shape a is deliberately NOT given a
# prior -- keeping it fixed means no new tuning choices and no non-conjugate step.
#
# The flat-prior variant of the original submission (mu_k ~ Gamma(1, 0.01) with b held
# fixed) is the special case b = 0.01 and is archived under flights_old/revision2/. Every
# model reported in Table 2 now carries the hierarchical prior, so the whole table comes
# from one code version.
#
# Fixed-D_k runs (the D_k = 1, 3, 5, 7, 9 columns) are produced by this same file: the
# driver passes constantinit=Dict("D_R"=>fill(D,R)) and fit restores D_R after every sweep.

include("../../helper/MatrixMF.jl")
include("../../helper/OrderStatsSampling.jl")
include("../../helper/PoissonOrderPMF.jl")
using Distributions
using Base.Threads

struct flights <: MatrixMF
    N::Int64
    M::Int64
    R::Int64
    Dmax::Int64
    a::Float64       # population shape for mu_k, FIXED at 1.0
    a0::Float64      # hyperprior shape for the population rate b
    b0::Float64      # hyperprior rate  for the population rate b
    alpha::Float64   # Beta prior on p, the OddBinomial success probability
    beta::Float64
end

logbinomial(n::Integer, k::Integer) = lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)

# The D update scores every candidate D against every flight on a route, but the parent
# Poisson cdf/pmf do not depend on D and repeated Y values on a route contribute the same
# term. So tabulate the distinct Y values per route once and weight by multiplicity.
# When mask === nothing the training Y are fixed across sweeps, so this is built once.
function route_ycounts(Y_NM, route_idx::Vector{Vector{Int}})
    R = length(route_idx)
    uY = Vector{Vector{Int}}(undef, R)
    cY = Vector{Vector{Int}}(undef, R)
    for r in 1:R
        counts = Dict{Int,Int}()
        for n in route_idx[r]
            y = Y_NM[n, 1]
            counts[y] = get(counts, y, 0) + 1
        end
        ks = sort!(collect(keys(counts)))
        uY[r] = ks
        cY[r] = [counts[k] for k in ks]
    end
    return uY, cY
end

function evalulateLogLikelihood(model::flights, state, data, info, row, col)
    Y = data["Y_NM"][row,col]
    route = data["routes_N"][row]
    mu = state["U_R"][route]
    D = state["D_R"][route]
    return D == 1 ? logpdf(Poisson(mu), Y) : logpmfOrderStatPoisson(Y, mu, D, div(D,2)+1)
end

function sample_likelihood(model::flights, mu, D, n=1)
    if D == 1
        return n == 1 ? rand(Poisson(mu)) : rand(Poisson(mu), n)
    else
        j = div(D,2) + 1
        return n == 1 ? rand(OrderStatistic(Poisson(mu), D, j)) :
                        rand(OrderStatistic(Poisson(mu), D, j), n)
    end
end

function sample_prior(model::flights, info=nothing, constantint=nothing)
    bmu = rand(Gamma(model.a0, 1/model.b0))
    U_R = rand(Gamma(model.a, 1/bmu), model.R)
    p = rand(Beta(model.alpha, model.beta))   #rho, drawn from its prior (was hardcoded .5)
    @assert mod(model.Dmax, 2) == 1
    D_R = 2 * rand(Binomial((model.Dmax - 1)/2, p), model.R) .+ 1
    return Dict("U_R"=>U_R, "p"=>p, "D_R"=>D_R, "bmu"=>bmu)
end

function forward_sample(model::flights; state=nothing, info=nothing)
    if isnothing(state); state = sample_prior(model, info); end
    U_R = state["U_R"]; D_R = state["D_R"]; routes_N = state["routes_N"]
    @assert model.M == 1
    Y_NM = zeros(Int, model.N, model.M)
    for n in 1:model.N
        Y_NM[n,1] = sample_likelihood(model, U_R[routes_N[n]], D_R[routes_N[n]])
    end
    return Dict("Y_NM"=>Y_NM), state
end

function backward_sample(model::flights, data, state, mask=nothing; skipupdatealways=nothing, skipupdate=nothing)
    Y_NM = copy(data["Y_NM"])
    routes_N = data["routes_N"]
    route_idx = data["route_idx"]::Vector{Vector{Int}}
    route_n = data["route_n"]::Vector{Int}
    U_R = copy(state["U_R"])
    D_R = Int.(copy(state["D_R"]))
    p = copy(state["p"])
    bmu = copy(state["bmu"])
    @assert model.M == 1

    # ---- latent Poisson sums ----
    # NOTE: :static is required -- indexing Z_R_nt by threadid() is only safe when tasks
    # cannot migrate between threads, which the default :dynamic schedule does not guarantee.
    nt = Threads.nthreads()
    Z_R_nt = [zeros(Int, model.R) for _ in 1:nt]
    @views @threads :static for n in 1:model.N
        tid = Threads.threadid()
        r = routes_N[n]
        mu = U_R[r]; D = D_R[r]
        if !isnothing(mask) && mask[n,1] == 1
            Y_NM[n,1] = D > 1 ? rand(OrderStatistic(Poisson(mu), D, div(D,2)+1)) : rand(Poisson(mu))
        end
        Z_R_nt[tid][r] += sampleSumGivenOrderStatistic(Y_NM[n,1], D, div(D,2)+1, Poisson(mu))
    end
    Z_R = sum(Z_R_nt)

    # ---- mu_k | b : Gamma conjugacy, against the LEARNED population rate b ----
    @views for r in 1:model.R
        U_R[r] = rand(Gamma(model.a + Z_R[r], 1 / (bmu + D_R[r]*route_n[r])))
    end

    # ---- population rate b | mu : conjugate ----
    bmu = rand(Gamma(model.a0 + model.R*model.a, 1 / (model.b0 + sum(U_R))))

    # ---- D_k update ----
    go = true
    if !isnothing(skipupdatealways) && "D_R" in skipupdatealways; go = false; end
    if !isnothing(skipupdate) && "D_R" in skipupdate; go = false; end

    if go
        logprobs_prior = [
            logbinomial(Int((model.Dmax - 1) ÷ 2), Int((d - 1) ÷ 2)) +
            (d - 1) * log(p) / 2 + (model.Dmax - d) * log(1 - p) / 2
            for d in 1:2:model.Dmax
        ]
        #distinct Y values per route, with multiplicities. Cached when nothing is imputed.
        tabs_y = isnothing(mask) ?
            get!(() -> route_ycounts(Y_NM, route_idx), data, "route_ycounts") :
            route_ycounts(Y_NM, route_idx)
        uY = tabs_y[1]::Vector{Vector{Int}}
        cY = tabs_y[2]::Vector{Vector{Int}}
        cand = collect(1:2:model.Dmax); ncand = length(cand)
        #coefficients for the cancellation-free order statistic pmf, one table per candidate
        #D, built once per sweep rather than once per route
        tabs = [orderstat_grid_coefs(d, (d ÷ 2) + 1) for d in cand]

        @views @threads :static for r in 1:model.R
            mu = U_R[r]; dist = Poisson(mu)
            logprobs = copy(logprobs_prior)
            pA = Vector{Float64}(undef, model.Dmax + 1)
            pE = Vector{Float64}(undef, model.Dmax + 1)
            pB = Vector{Float64}(undef, model.Dmax + 1)
            uYr = uY[r]; cYr = cY[r]
            for i in eachindex(uYr)
                y = uYr[i]; c = cYr[i]
                #these do not depend on the candidate D, so evaluate once and reuse
                F = cdf(dist, y); f = pdf(dist, y); lf = logpdf(dist, y)
                for ci in 1:ncand
                    d = cand[ci]
                    if d == 1
                        logprobs[ci] += c * lf
                    else
                        j = (d ÷ 2) + 1
                        v = logpmf_orderstat_grid(F, f, d, j, tabs[ci], pA, pE, pB, lf)
                        #grid underflowed; fall back to the BigFloat-guarded pmf
                        isnan(v) && (v = logpmfOrderStatPoisson(y, mu, d, j))
                        logprobs[ci] += c * v
                    end
                end
            end
            # Gumbel-max trick
            D_R[r] = 2 * argmax(rand(Gumbel(0, 1), ncand) .+ logprobs) - 1
        end
        p = rand(Beta(model.alpha + (sum(D_R)- model.R)/2, model.beta + (model.Dmax*model.R - sum(D_R))/2))
    end

    return data, Dict("U_R"=>U_R, "p"=>p, "D_R"=>D_R, "bmu"=>bmu)
end
