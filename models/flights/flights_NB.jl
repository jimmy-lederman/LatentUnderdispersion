# Median-of-D Negative Binomial competitor for Section 7.1, with the same hierarchical
# treatment of the route-level scale as flights.jl.
#
#   Y_i     ~ median of D iid NB(r_k, p_k),   k = route[i],   D FIXED
#   r_k | b ~ Gamma(a, rate b),  b ~ Gamma(a0, rate b0)    (as in flights.jl)
#   p_k     ~ Beta(alpha_p, beta_p)
#
# MOTIVATION. With a Poisson parent the achievable dispersion is a DISCRETE ladder --
# Var/Mean = 1.00, 0.45, 0.29, 0.21, 0.17 for D = 1, 3, 5, 7, 9 at mu = 136 -- and 57% of
# routes have empirical dispersion in the gap between the D=3 and D=1 rungs, while ~45
# routes are overdispersed and cannot be represented at all. A NegBin parent has dispersion
# 1/p, so median-of-D NB reaches f(D)/p for continuous p: it fills the ladder and covers
# dispersion > 1.
#
# D IS FIXED, NOT INFERRED, and that is the point. Dispersion is f(D_k)/p_k, so D_k and p_k
# are identified only jointly through it; with D free the two trade off along a ridge and
# neither is pinned. Holding D fixed leaves p_k to carry dispersion continuously, which it
# can, and the arm reported in Section 7.1 is the D = 9 one the text describes ("a
# continuous dispersion parameter p_k and fixed order D_k = 9"). The earlier D-inferring
# variant is archived under flights_old/revision2/flights_mednb.jl; it appeared in no table.
#
# Augmentation is the one the genes model uses (models/genes/genes_final.jl):
#   sum of the D latent NB draws  ->  CRT  ->  Beta/Gamma conjugacy for p_k and r_k.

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
    # Allocation-free. The idiomatic form, 1 + sum(rand.(Bernoulli.([R/(R+i-1) for i in 2:Y]))),
    # builds three O(Y) temporaries per call. Here Y is the latent NB sum, roughly
    # D * mean ~ 760 for the flights data, and the call happens once per flight per sweep
    # (42,773 times), so that is ~32M draws behind ~128k array allocations every sweep.
    # Same draws, same distribution: rand() < R/(R+i-1) is rearranged to avoid the divide.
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

# ---------------------------------------------------------------------------------------
# The p_k update.
#
# The conjugate step cannot learn p at this data scale: p | . ~ Beta(a + D*n*r, b + Z2)
# with Z2 the latent sum drawn UNDER the current p, so the conditional is centred on where
# it already is (measured: from starts 0.15/0.30/0.60/0.90 it moved to 0.143/0.282/0.587/
# 0.898 in 300 sweeps). The informative direction changes dispersion at FIXED mean, and
# that direction moves p and r together via r = mu*p/(1-p) -- a coordinate move cannot
# follow it.
#
# So reparameterise (r, p) -> (mu, p) and update p | mu. The Jacobian of r = mu*p/(1-p) at
# fixed mu is dr/dmu = p/(1-p), giving the log-weight below. Scoring is on the OBSERVED Y
# through the order-statistic pmf, not on latent draws generated under the current p.
# Verified beforehand that a route's own flights do pin its dispersion this way: implied
# dispersion at the profile maximum matched the empirical to a few percent, with 1.6-11.5
# nats of curvature at +/-0.1 in p.
#
# Which p-update to use. Set MEDNB_P_MODE before including this file.
#   :mh10       marginal RW-MH on logit(p) every 10th sweep, conjugate otherwise (default,
#               what the campaign ran)
#   :mh1        the same move every sweep
#   :slice1     slice sampling on logit(p) every sweep -- same marginal target, no proposal sd
#   :initgriddy griddy p for the first MEDNB_INIT_GRIDDY sweeps, then the conjugate update
#   :conj       nothing special: the conjugate Beta update on every sweep
# Running the marginal move periodically rather than only during burn-in matters: the
# conjugate step is near-self-confirming, so a burn-in-only schedule would leave p frozen
# wherever the marginal step last put it, giving an artificially narrow dispersion posterior.
# The comparison of these modes is archived under
# analysis/flights/older_runflights/revision2/pmove/.
const P_MODE        = Symbol(get(ENV, "MEDNB_P_MODE", "mh10"))
const P_MH_EVERY    = P_MODE === :mh10 ? 10 : 1
const P_INIT_GRIDDY = parse(Int, get(ENV, "MEDNB_INIT_GRIDDY", "250"))
const P_MH_NPROP    = 5
const P_MH_SD       = 0.6      # random-walk sd on the logit scale
# The marginal target is a sum over every distinct Y in a route, so it is sharply peaked:
# a width of 1.0 on the logit scale put nearly every point outside the slice and spent the
# whole shrinkage budget. 0.05 is the observed posterior scale of logit(p); stepping out
# covers the case where it is too small, so this is a starting scale, not a tuned proposal.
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

# Random-walk Metropolis on logit(p), holding the fitted mean fixed. One likelihood
# evaluation per proposal instead of the grid's 24, and p stays continuous rather than
# being pinned to lattice points. Proposal is symmetric in logit space, so the accept
# ratio carries the log|dp/dtheta| = log(p(1-p)) terms and nothing else.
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

# Slice sampling on logit(p) at fixed mean, on the same marginal target the MH move scores.
# Stepping out then shrinking, so the width is a starting scale rather than a tuning knob:
# too small a w costs a few extra target evaluations, it does not bias the draw.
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
        # slice and biases p downward -- it put mu at 200 against 134 for every other mode.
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

    # ---- p_k | . : Beta conjugacy. Each flight contributes D draws from NB(r_k, p_k),
    #      and the sum of D*n_k iid NB(r_k, p) is NB(D*n_k*r_k, p).
    # The clamp is a numerical guard, not a modelling choice. Dispersion is f(D)/p, so
    # p -> 0 means an ever more overdispersed parent; the latent sums Z2 then grow without
    # bound and OVERFLOW Int64, which surfaces as a negative Beta parameter and kills the
    # chain (observed at D = 9). At PMIN = 1e-4 the implied dispersion ceiling is
    # f(D)/PMIN >= 1670, against a maximum empirical route dispersion of about 2 -- so the
    # bound is far outside the region the data support and never binds in practice.
    # The MARGINAL move runs every P_MH_EVERY sweeps, the conjugate one otherwise. Never
    # both in the same sweep -- the conjugate draw would just be overwritten, and it is the
    # marginal move that actually learns p.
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
