# STAR factor model with non-negative factor priors (referee 2, revision 2). ONE model
# serves both the Section 6.3 sweep and the Appendix D.3 sparse-prior study; they differ
# only in the sampler and in how far a and c are pushed below 1.
#
#   Y_ij = y  <=>  Z_ij in (g(y), g(y+1)],   zero bin (-inf, g(1)]
#   Z_ij ~ N(mu_ij, sigma2),   mu_ij = sum_k U_ik V_kj
#   U_:k ~ Dirichlet(a * 1_N),  V_kj ~ Gamma(shape c, rate d),  sigma2 ~ IG(a0, b0)
#
# FLOOR BINNING, and that is the point. The earlier convention was ceil-style, zero bin
# (-inf, g(0) = 0]. With mu constrained non-negative that caps P(Y = 0) = Phi((0-mu)/sigma)
# at 1/2, so it cannot fit data with more than half zeros AT ALL -- on a 59%-zero dataset
# it produced an apparent "STAR degrades on sparse data" result that was entirely an
# artifact of the bins. Here P(Y = 0) -> 1 as mu -> 0. The ceil variant is archived under
# models/STARmodels/revision2/.
#
# WHERE CONJUGACY STOPS. Exact Gibbs holds only at a = c = 1:
#
#   U mass-shift on [0,s]:  p(t) prop. exp(-A t^2/2 + B t) * t^(a-1) (s-t)^(a-1)
#   V weight on (0,Inf):    p(t) prop. exp(-A t^2/2 + B t) * t^(c-1)
#
# with the gamma RATE already folded into B. At a = c = 1 both power factors vanish and the
# conditionals are truncated normals. Away from 1 they are not standard, and for a, c < 1
# they diverge at the boundary -- exactly where a Gaussian proposal has no mass.
#
# SAMPLERS, selected by `sampler`:
#   :exact  the a = c = 1 truncated-normal draw. THE DEFAULT, and what the Section 6.3
#           sweep fits; backward_sample asserts a == c == 1 under it, so a configuration
#           that silently left the conjugate regime cannot be fitted with it by accident.
#   :mh     independence Metropolis-Hastings proposing from the a = c = 1 truncated-normal
#           conditional, accepting on the ratio of the power factors. The natural
#           implementation, and the one whose acceptance rate degrades as a, c fall.
#   :slice  slice sampling on the exact log conditional. Bounded shrinkage for U, step-out
#           on the right for V. Handles the boundary singularity, at several density
#           evaluations per update.
#
# Neither non-conjugate sampler is a strawman: :mh proposes from the best available closed
# form and :slice needs no tuning. Report whichever does better.
#
# This file used to be two: STARMFNN.jl (exact only, asserting a = c = 1) and
# STARMFNNsparse.jl (the general version). They were verified to agree draw for draw at
# a = c = 1 before being merged, and the duplication is what let an earlier bug hide --
# :slice and :mh once short-circuited to the closed form at a = 1, so Appendix D.3 reported
# the conjugate sampler under their names. Only :exact short-circuits.

include("../../helper/MatrixMF.jl")
using Distributions
using LinearAlgebra
using LogExpFunctions

struct STARMFNN{F1,F2} <: MatrixMF
    N::Int64
    M::Int64
    K::Int64
    a::Float64        # Dirichlet concentration for columns of U_NK
    c::Float64        # gamma shape for V_KM
    d::Float64        # gamma rate for V_KM
    a0::Float64       # InverseGamma shape for sigma2
    b0::Float64       # InverseGamma scale for sigma2
    g::F1
    g_inv::F2
    sampler::Symbol   # :mh, :slice, or :exact
end

# The Section 6.3 form: no sampler argument means the exact conjugate kernel.
STARMFNN(N, M, K, a, c, d, a0, b0, g, g_inv) =
    STARMFNN(N, M, K, a, c, d, a0, b0, g, g_inv, :exact)

function STARlogpmf(model::STARMFNN, x, mu, sigma2)
    std = sqrt(sigma2)
    if x == 0
        return logcdf(Normal(), (model.g(1) - mu) / std)      # zero bin (-inf, g(1)]
    end
    hi = logcdf(Normal(), (model.g(x + 1) - mu) / std)
    lo = logcdf(Normal(), (model.g(x) - mu) / std)
    return hi + log1mexp(min(lo - hi, -1e-12))
end

"Y = y <=> Z in (g(y), g(y+1)]; z <= g(1) maps to 0. Matches STARMFNN.jl."
function ytoz_floor(model::STARMFNN, z)
    z <= model.g(1) && return 0.0
    return ceil(model.g_inv(z)) - 1
end

function evalulateLogLikelihood(model::STARMFNN, state, data, info, row, col)
    Y = data["Y_NM"][row, col]
    mu = dot(state["U_NK"][row, :], state["V_KM"][:, col])
    return STARlogpmf(model, Y, mu, state["sigma2"])
end

function sample_prior(model::STARMFNN, info=nothing)
    dhyper = sample_rate_prior()
    U_NK = rand(Dirichlet(fill(model.a, model.N)), model.K)
    V_KM = rand(Gamma(model.c, 1 / dhyper), model.K, model.M)
    sigma2 = rand(InverseGamma(model.a0, model.b0))
    return Dict("U_NK" => U_NK, "V_KM" => V_KM, "sigma2" => sigma2, "d" => dhyper)
end

function forward_sample(model::STARMFNN; state=nothing, info=nothing)
    if isnothing(state)
        state = sample_prior(model)
    end
    Mu_NM = state["U_NK"] * state["V_KM"]
    sigma2 = state["sigma2"]
    Z_NM = rand.(Normal.(Mu_NM, sqrt(sigma2)))
    Y_NM = zeros(model.N, model.M)
    for n in 1:model.N, m in 1:model.M
        Y_NM[n, m] = ytoz_floor(model, Z_NM[n, m])
    end
    state["Z_NM"] = Z_NM
    return Dict("Y_NM" => Y_NM), state
end

# ---------------------------------------------------------------- samplers

"Truncated draw from exp(-A t^2/2 + B t) on [lower, upper]; the a = c = 1 case."
function truncgauss(A, B, lower, upper)
    if A > 0 && isfinite(A) && isfinite(B)
        return rand(Truncated(Normal(B / A, sqrt(1 / A)), lower, upper))
    elseif B < 0
        return rand(Truncated(Exponential(-1 / B), lower, upper))
    elseif isfinite(upper)
        return lower + (upper - lower) * rand()
    else
        error("improper conditional in truncgauss: A=$A, B=$B on [$lower, Inf)")
    end
end

"""Slice sample on the bounded interval (lo, hi).

No stepping out is needed: the support is bounded, so (lo, hi) always brackets
the slice. For shape < 1 the density diverges at the endpoints, which shrinkage
handles -- the slice simply includes neighborhoods of both.
"""
function slice_bounded(f, t0, lo, hi; maxshrink=200)
    y = f(t0) + log(rand())
    isfinite(y) || return t0
    L, R = lo, hi
    for _ in 1:maxshrink
        t = L + (R - L) * rand()
        if f(t) > y
            return t
        elseif t < t0
            L = t
        else
            R = t
        end
    end
    return t0
end

"""Slice sample on (0, Inf).

The left end needs no stepping: for shape < 1 the density diverges at 0 so the
slice always reaches it, and for shape >= 1 zero is a valid bracket either way.
Only the right end is stepped out.
"""
function slice_positive(f, t0, w; maxstep=60, maxshrink=200)
    y = f(t0) + log(rand())
    isfinite(y) || return t0
    R = t0 + w
    for _ in 1:maxstep
        f(R) > y || break
        R += w
    end
    L = 0.0
    for _ in 1:maxshrink
        t = L + (R - L) * rand()
        if f(t) > y
            return t
        elseif t < t0
            L = t
        else
            R = t
        end
    end
    return t0
end

# ---------------------------------------------------------------- updates

function update_Z!(model::STARMFNN, Y_NM, Z_NM, Mu_NM, sigma2, mask)
    sd = sqrt(sigma2)
    g1 = model.g(1)
    @views for n in 1:model.N
        for m in 1:model.M
            if !isnothing(mask) && mask[n, m] == 1
                z = rand(Normal(Mu_NM[n, m], sd))
                Y_NM[n, m] = ytoz_floor(model, z)
            end
            if Y_NM[n, m] == 0
                Z_NM[n, m] = rand(Truncated(Normal(Mu_NM[n, m], sd), -Inf, g1))
            else
                Z_NM[n, m] = rand(Truncated(Normal(Mu_NM[n, m], sd),
                                            model.g(Y_NM[n, m]), model.g(Y_NM[n, m] + 1)))
            end
        end
    end
end

"U mass-shift update; returns (n_accepted, n_proposed) for the MH sampler."
function update_U!(model::STARMFNN, U_NK, V_KM, Z_NM, Mu_NM, sigma2)
    a = model.a
    nacc = 0; ntry = 0
    @views for k in 1:model.K
        for i1 in 1:(model.N - 1)
            i2 = model.N
            s = U_NK[i1, k] + U_NK[i2, k]
            s <= 0 && continue
            A = 0.0; B = 0.0
            for j in 1:model.M
                v = V_KM[k, j]
                e = Z_NM[i1, j] - (Mu_NM[i1, j] - U_NK[i1, k] * v)
                w = Z_NM[i2, j] - (Mu_NM[i2, j] - U_NK[i2, k] * v) - s * v
                A += 2 * v^2
                B += v * (e - w)
            end
            A /= sigma2
            B /= sigma2
            told1 = U_NK[i1, k]
            told2 = U_NK[i2, k]

            t = told1
            # NOTE: only :exact short-circuits to the closed form. :slice and :mh run their
            # own kernel even at a = 1, where the target IS the truncated normal -- so the
            # a = 1 column measures what those samplers cost and how well they mix, rather
            # than silently reporting the conjugate draw under their name.
            if model.sampler === :exact
                t = truncgauss(A, B, 0.0, s)
            elseif model.sampler === :mh
                prop = truncgauss(A, B, 0.0, s)
                ntry += 1
                # proposal IS the a = 1 conditional, so it cancels exactly and
                # the ratio is only the power factors the proposal omits.
                #
                # The clamp is not cosmetic. truncgauss can return a value a
                # rounding error outside [0, s], and at a = 0.01 that made
                # log(s - prop) throw a DomainError on -1.8e-14. Below roughly
                # a = 0.05 the conditional's mass genuinely lies within machine
                # epsilon of the simplex boundary, so Float64 cannot represent it
                # faithfully however the update is written -- that is a property
                # of the target, not of this sampler.
                eps_s = 4 * eps(max(s, 1.0))
                if s <= 8 * eps_s
                    t = told1                       # interval too narrow to move in
                else
                    p1 = clamp(prop,  eps_s, s - eps_s)
                    t1 = clamp(told1, eps_s, s - eps_s)
                    lr = (a - 1) * (log(p1) + log(s - p1) - log(t1) - log(s - t1))
                    if isfinite(lr) && log(rand()) < lr
                        t = p1; nacc += 1
                    else
                        t = told1
                    end
                end
            else  # :slice
                # `let` rebinds the captures: without it, defining this closure boxes
                # A, B, a and s for the WHOLE function, so the :exact path above pays
                # a dynamic-dispatch penalty for a branch it never takes (U 15x, V 9x).
                t = let A = A, B = B, a = a, s = s
                    f(x) = -A * x^2 / 2 + B * x + (a - 1) * (log(x) + log(s - x))
                    slice_bounded(f, clamp(told1, 1e-12 * s, s - 1e-12 * s), 0.0, s)
                end
            end

            U_NK[i1, k] = t
            U_NK[i2, k] = s - t
            for j in 1:model.M
                Mu_NM[i1, j] += (t - told1) * V_KM[k, j]
                Mu_NM[i2, j] += ((s - t) - told2) * V_KM[k, j]
            end
        end
    end
    return nacc, ntry
end

"V weight update; returns (n_accepted, n_proposed) for the MH sampler."
function update_V!(model::STARMFNN, U_NK, V_KM, Z_NM, Mu_NM, sigma2, drate=model.d)
    c = model.c
    nacc = 0; ntry = 0
    @views for k in 1:model.K
        for j in 1:model.M
            A = 0.0; B = 0.0
            for i in 1:model.N
                u = U_NK[i, k]
                e = Z_NM[i, j] - (Mu_NM[i, j] - u * V_KM[k, j])
                A += u^2
                B += u * e
            end
            A /= sigma2
            B = B / sigma2 - drate      # gamma RATE folds into the linear term
            vold = V_KM[k, j]

            vnew = vold
            if model.sampler === :exact        # see update_U!: samplers run at c = 1 too
                vnew = truncgauss(A, B, 0.0, Inf)
            elseif model.sampler === :mh
                prop = truncgauss(A, B, 0.0, Inf)
                ntry += 1
                # same guard as the U update: the support is (0, Inf), so only
                # the lower end can underflow
                p1 = max(prop, floatmin(Float64))
                v1 = max(vold, floatmin(Float64))
                lr = (c - 1) * (log(p1) - log(v1))
                if isfinite(lr) && log(rand()) < lr
                    vnew = p1; nacc += 1
                else
                    vnew = vold
                end
            else  # :slice
                vnew = let A = A, B = B, c = c, vold = vold   # see update_U!
                    f(x) = -A * x^2 / 2 + B * x + (c - 1) * log(x)
                    w = A > 0 ? max(sqrt(1 / A), 1e-8) : max(vold, 1.0)
                    slice_positive(f, max(vold, 1e-12), w)
                end
            end

            V_KM[k, j] = vnew
            for i in 1:model.N
                Mu_NM[i, j] += U_NK[i, k] * (vnew - vold)
            end
        end
    end
    return nacc, ntry
end

function update_sigma2(model::STARMFNN, Z_NM, Mu_NM)
    resid = Z_NM .- Mu_NM
    return rand(InverseGamma(model.a0 + model.N * model.M / 2,
                             model.b0 + sum(resid .^ 2) / 2))
end

function backward_sample(model::STARMFNN, data, state, mask=nothing)
    if model.sampler === :exact
        @assert model.a == 1 "the :exact simplex Gibbs update requires Dirichlet concentration a == 1; use :slice or :mh"
        @assert model.c == 1 "the :exact truncated-normal update for V requires gamma shape c == 1; use :slice or :mh"
    end
    Y_NM = copy(data["Y_NM"])
    U_NK = copy(state["U_NK"])
    V_KM = copy(state["V_KM"])
    sigma2 = copy(state["sigma2"])
    Mu_NM = U_NK * V_KM
    Z_NM = zeros(model.N, model.M)

    dhyper = get(state, "d", model.d)
    update_Z!(model, Y_NM, Z_NM, Mu_NM, sigma2, mask)
    au, tu = update_U!(model, U_NK, V_KM, Z_NM, Mu_NM, sigma2)
    av, tv = update_V!(model, U_NK, V_KM, Z_NM, Mu_NM, sigma2, dhyper)
    sigma2 = update_sigma2(model, Z_NM, Mu_NM)
    # d | V stays conjugate for ANY shape c: Gamma(e0 + n*c, f0 + sum(V))
    dhyper = sample_rate_hyper(V_KM, model.c)

    state = Dict("U_NK" => U_NK, "V_KM" => V_KM, "sigma2" => sigma2,
                 "Z_NM" => Z_NM, "d" => dhyper,
                 "accU" => tu > 0 ? au / tu : NaN,
                 "accV" => tv > 0 ? av / tv : NaN)
    return data, state
end
