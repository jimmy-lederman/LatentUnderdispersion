# Section 7.1 competitor: median-of-D negative binomial, hierarchical route scale.

include("../../helper/MatrixMF.jl")
include("../../helper/OrderStatsSampling.jl")
include("../../helper/PoissonOrderPMF.jl")
include("../../helper/NegBinPMF.jl")   # logpmfOrderStatNegBin
using Distributions
using Base.Threads

struct flights_NB <: MatrixMF
    N::Int64
    M::Int64
    R::Int64
    D::Int64          # FIXED order of the median; must be odd
    a::Float64        # shape of the r_k population prior (fixed, as in flights.jl)
    a0::Float64       # hyperprior shape for the population rate b
    b0::Float64       # hyperprior rate  for the population rate b
    alpha_p::Float64  # Beta prior on the per-route p_k
    beta_p::Float64
end

# distinct Y values per route with multiplicities; the p move scores each one once
# rather than once per flight. Cached when nothing is imputed.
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

# Chinese-restaurant-table samplers, as in models/genes/genes_final.jl
function sampleCRT_nb(Y, R)
    Y <= 0 && return 0
    Y == 1 && return 1
    c = 1
    @inbounds for i in 2:Y
        rand() * (R + i - 1) < R && (c += 1)
    end
    return c
end
function sampleCRTlecam_nb(Y, R, tol = 0.4)
    Ymax = R * (1 / tol - 1)
    (Y <= Ymax || Y <= 100) && return sampleCRT_nb(Y, R)
    out = sampleCRT_nb(Int(floor(Ymax)), R)
    mu = R * (SpecialFunctions.polygamma(0, R + Y) - SpecialFunctions.polygamma(0, R + Ymax))
    return out + rand(Poisson(mu))
end

function evalulateLogLikelihood(model::flights_NB, state, data, info, row, col)
    Y = data["Y_NM"][row, col]
    k = data["routes_N"][row]
    r = state["r_R"][k]; p = state["p_R"][k]; D = state["D_R"][k]
    return D == 1 ? logpdf(NegativeBinomial(r, p), Y) :
                    logpmfOrderStatNegBin(Y, r, p, D, div(D, 2) + 1)
end

function sample_likelihood(model::flights_NB, r, p, D, n = 1)
    d = D == 1 ? NegativeBinomial(r, p) : OrderStatistic(NegativeBinomial(r, p), D, div(D, 2) + 1)
    return n == 1 ? rand(d) : rand(d, n)
end

function sample_prior(model::flights_NB, info = nothing, constantint = nothing)
    @assert isodd(model.D) "D must be odd; got $(model.D)"
    bmu = rand(Gamma(model.a0, 1 / model.b0))
    r_R = rand(Gamma(model.a, 1 / bmu), model.R)
    p_R = rand(Beta(model.alpha_p, model.beta_p), model.R)
    # D_R is carried in the state, constant at model.D, so the saved sample dicts keep the
    # same shape as every other flights model and summarize_flights.jl needs no special case
    return Dict("r_R" => r_R, "p_R" => p_R, "D_R" => fill(model.D, model.R), "bmu" => bmu)
end

function forward_sample(model::flights_NB; state = nothing, info = nothing)
    isnothing(state) && (state = sample_prior(model, info))
    routes_N = state["routes_N"]
    Y_NM = zeros(Int, model.N, model.M)
    for n in 1:model.N
        k = routes_N[n]
        Y_NM[n, 1] = sample_likelihood(model, state["r_R"][k], state["p_R"][k], model.D)
    end
    return Dict("Y_NM" => Y_NM), state
end

const P_MODE        = Symbol(get(ENV, "MEDNB_P_MODE", "mh10"))
const P_MH_EVERY    = P_MODE === :mh10 ? 10 : 1
const P_INIT_GRIDDY = parse(Int, get(ENV, "MEDNB_INIT_GRIDDY", "250"))
const P_MH_NPROP    = 5
const P_MH_SD       = 0.6      # random-walk sd on the logit scale
const P_SLICE_W     = 0.05
const PGRID         = collect(0.03:0.04:0.95)

# marginal log-target for p at fixed mean mu, on the curve r = mu*p/(1-p)
@inline function logtarget_p(pc, mu, D, j, uYk, cYk, model, T, pA, pE, pB, bmu)
    (pc <= 0 || pc >= 1) && return -Inf
    rc = mu * pc / (1 - pc)
    (rc <= 0 || !isfinite(rc)) && return -Inf
    dist = NegativeBinomial(rc, pc)
    acc = 0.0
    @inbounds for i in eachindex(uYk)
        y = uYk[i]
        F = cdf(dist, y); f = pdf(dist, y); lf = logpdf(dist, y)
        v = D == 1 ? lf : logpmf_orderstat_grid(F, f, D, j, T, pA, pE, pB, lf)
        isnan(v) && (v = -Inf)
        acc += cYk[i] * v
    end
    acc += (model.a - 1) * log(rc) - bmu * rc                       # prior on r
    acc += (model.alpha_p - 1) * log(pc) + (model.beta_p - 1) * log(1 - pc)
    acc += log(pc) - log(1 - pc)                                    # Jacobian dr/dmu
    return acc
end

function mh_p!(r_R, p_R, uY, cY, model, T, bmu)
    D = model.D; j = div(D, 2) + 1
    pA = Vector{Float64}(undef, D + 1)
    pE = Vector{Float64}(undef, D + 1)
    pB = Vector{Float64}(undef, D + 1)
    nacc = 0; ntry = 0
    @inbounds for k in 1:model.R
        uYk = uY[k]; isempty(uYk) && continue
        cYk = cY[k]
        mu = r_R[k] * (1 - p_R[k]) / p_R[k]
        (mu <= 0 || !isfinite(mu)) && continue
        pcur = p_R[k]
        lcur = logtarget_p(pcur, mu, D, j, uYk, cYk, model, T, pA, pE, pB, bmu) +
               log(pcur) + log(1 - pcur)
        for _ in 1:P_MH_NPROP
            th = log(pcur / (1 - pcur)) + P_MH_SD * randn()
            pp = 1 / (1 + exp(-th))
            lp = logtarget_p(pp, mu, D, j, uYk, cYk, model, T, pA, pE, pB, bmu) +
                 log(pp) + log(1 - pp)
            ntry += 1
            if log(rand()) < lp - lcur
                pcur = pp; lcur = lp; nacc += 1
            end
        end
        p_R[k] = pcur
        r_R[k] = mu * pcur / (1 - pcur)
    end
    return nacc / max(ntry, 1)
end

function slice_p!(r_R, p_R, uY, cY, model, T, bmu)
    D = model.D; j = div(D, 2) + 1
    pA = Vector{Float64}(undef, D + 1)
    pE = Vector{Float64}(undef, D + 1)
    pB = Vector{Float64}(undef, D + 1)
    nev = 0
    @inbounds for k in 1:model.R
        uYk = uY[k]; isempty(uYk) && continue
        cYk = cY[k]
        mu = r_R[k] * (1 - p_R[k]) / p_R[k]
        (mu <= 0 || !isfinite(mu)) && continue
        # target in theta = logit(p); the log|dp/dtheta| = log(p(1-p)) term is the Jacobian
        ftheta = function (th)
            pp = 1 / (1 + exp(-th))
            (pp <= 0 || pp >= 1) && return -Inf
            nev += 1
            return logtarget_p(pp, mu, D, j, uYk, cYk, model, T, pA, pE, pB, bmu) +
                   log(pp) + log(1 - pp)
        end
        th0 = log(p_R[k] / (1 - p_R[k]))
        f0 = ftheta(th0)
        isfinite(f0) || continue
        y = f0 + log(rand())
        L = th0 - P_SLICE_W * rand(); Rb = L + P_SLICE_W
        for _ in 1:20; ftheta(L) > y ? (L -= P_SLICE_W) : break; end
        for _ in 1:20; ftheta(Rb) > y ? (Rb += P_SLICE_W) : break; end
        # On exhaustion KEEP th0. Returning the last rejected point is not a draw from the
        # slice and biases p downward, it put mu at 200 against 134 for every other mode.
        th = th0
        for _ in 1:80
            cand = L + (Rb - L) * rand()
            if ftheta(cand) > y
                th = cand; break
            end
            cand < th0 ? (L = cand) : (Rb = cand)
        end
        pnew = 1 / (1 + exp(-th))
        p_R[k] = pnew
        r_R[k] = mu * pnew / (1 - pnew)
    end
    return nev / max(model.R, 1)      # target evaluations per route, for the cost column
end

function griddy_p!(r_R, p_R, uY, cY, model, T, bmu)
    D = model.D; j = div(D, 2) + 1
    pA = Vector{Float64}(undef, D + 1)
    pE = Vector{Float64}(undef, D + 1)
    pB = Vector{Float64}(undef, D + 1)
    logw = Vector{Float64}(undef, length(PGRID))
    @inbounds for k in 1:model.R
        uYk = uY[k]; isempty(uYk) && continue
        cYk = cY[k]
        mu = r_R[k] * (1 - p_R[k]) / p_R[k]      # hold the fitted mean fixed
        (mu <= 0 || !isfinite(mu)) && continue
        for (gi, pc) in enumerate(PGRID)
            logw[gi] = logtarget_p(pc, mu, D, j, uYk, cYk, model, T, pA, pE, pB, bmu)
        end
        gbest = 1; best = -Inf
        for gi in eachindex(PGRID)
            v = logw[gi] + rand(Gumbel(0, 1))
            v > best && (best = v; gbest = gi)
        end
        p_R[k] = PGRID[gbest]
        r_R[k] = mu * p_R[k] / (1 - p_R[k])
    end
    return nothing
end

function backward_sample(model::flights_NB, data, state, mask = nothing;
                         skipupdatealways = nothing, skipupdate = nothing)
    Y_NM = copy(data["Y_NM"])
    routes_N = data["routes_N"]
    route_idx = data["route_idx"]::Vector{Vector{Int}}
    route_n = data["route_n"]::Vector{Int}
    r_R = copy(state["r_R"]); p_R = copy(state["p_R"]); bmu = copy(state["bmu"])
    D = model.D; j = div(D, 2) + 1
    @assert model.M == 1

    # ---- latent NB sums (Z2) and their CRT counts (Z1), accumulated per route ----
    nt = Threads.nthreads()
    Z2_nt = [zeros(Int, model.R) for _ in 1:nt]
    Z1_nt = [zeros(Int, model.R) for _ in 1:nt]
    @views @threads :static for n in 1:model.N
        tid = Threads.threadid()
        k = routes_N[n]
        r = r_R[k]; p = p_R[k]
        if !isnothing(mask) && mask[n, 1] == 1
            Y_NM[n, 1] = sample_likelihood(model, r, p, D)
        end
        z2 = sampleSumGivenOrderStatistic(Y_NM[n, 1], D, j, NegativeBinomial(r, p))
        Z2_nt[tid][k] += z2
        z2 > 0 && (Z1_nt[tid][k] += sampleCRTlecam_nb(z2, D * r))
    end
    Z2_R = sum(Z2_nt); Z1_R = sum(Z1_nt)

    tabs_y = isnothing(mask) ?
        get!(() -> route_ycounts(Y_NM, route_idx), data, "route_ycounts") :
        route_ycounts(Y_NM, route_idx)
    uY = tabs_y[1]::Vector{Vector{Int}}
    cY = tabs_y[2]::Vector{Vector{Int}}
    T = orderstat_grid_coefs(D, j)

    sweep = get(state, "sweep", 0) + 1
    do_marginal = P_MODE === :conj       ? false :
                  P_MODE === :initgriddy ? (sweep <= P_INIT_GRIDDY) :
                  (sweep % P_MH_EVERY == 0)
    if !do_marginal
        @views for k in 1:model.R
            p_R[k] = clamp(rand(Beta(model.alpha_p + D * route_n[k] * r_R[k],
                                     model.beta_p + Z2_R[k])), 1e-4, 1 - 1e-12)
        end
    end

    # ---- r_k | . : Gamma conjugacy through the CRT counts ----
    @views for k in 1:model.R
        r_R[k] = rand(Gamma(model.a + Z1_R[k],
                            1 / (bmu + D * route_n[k] * log(1 / p_R[k]))))
    end

    # ---- p_k | mu : mean-preserving move along r = mu*p/(1-p) ----
    accrate = !do_marginal ? NaN :
              P_MODE === :slice1     ? slice_p!(r_R, p_R, uY, cY, model, T, bmu) :
              P_MODE === :initgriddy ? griddy_p!(r_R, p_R, uY, cY, model, T, bmu) :
                                       mh_p!(r_R, p_R, uY, cY, model, T, bmu)

    # ---- population rate b | r : conjugate (same hierarchy as flights.jl) ----
    bmu = rand(Gamma(model.a0 + model.R * model.a, 1 / (model.b0 + sum(r_R))))

    return data, Dict("r_R" => r_R, "p_R" => p_R, "D_R" => fill(D, model.R), "bmu" => bmu,
                      "sweep" => sweep, "p_accrate" => accrate)
end
