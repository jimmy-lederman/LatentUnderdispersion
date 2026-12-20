# Section 7.2 COVID model: order statistic counts with a gamma-Markov phi prior.
include("../../helper/MatrixMF.jl")
include("../../helper/OrderStatsSampling.jl")
include("../../helper/PoissonOrderPMF.jl")
using PolyaGammaHybridSamplers
using Distributions
using LogExpFunctions
using LinearAlgebra
using SpecialFunctions
using Base.Threads

BLAS.set_num_threads(1)

function sampleCRT(Y, R)
    Y <= 1 && return Y
    out = 1
    @inbounds for i in 2:Y
        out += rand() < R / (R + i - 1)
    end
    return out
end

const CRT_TOL = Ref(0.02)
const TAU_NAIVE = Ref(false)
# Group moves on each factor's trajectory (phi_group_move!), off by default; the cluster
# driver and the test harness switch it on. See the function for what it does.
const PHI_GROUP = Ref(false)
const PHI_GROUP_J = Ref(8)      # number of smooth basis functions (cosines of order 1..J)
function sampleCRTlecam(Y::Integer, R::Real, tol=CRT_TOL[])
    tol <= 0 && return sampleCRT(Y, R)
    Y_max = floor(Int, R * (1/tol - 1))
    if Y <= Y_max || Y <= 100
        return sampleCRT(Y, R)
    else
        out = sampleCRT(Y_max, R)
        mu = R * (polygamma(0, R + Y) - polygamma(0, R + Y_max))
        return out + rand(Poisson(mu))
    end
end


struct covid4 <: MatrixMF
    N::Int64
    M::Int64
    K::Int64
    Q::Int64
    Dmax::Int64
    a::Float64
    b::Float64
    c::Float64
    d::Float64
    g::Float64 
    h::Float64
    start_V1::Float64
    start_V2::Float64
    alpha0::Float64
    beta0::Float64
    tauc::Float64
    taud::Float64
    start_tau::Float64
    hier_b::Bool
    # Interleave the multiplicative scale move on (theta_{:,k}, phi_{k,:}). Pure sampler
    # change, the target posterior is untouched. See scale_move! below.
    scale_move::Bool
    # Interleave a marginal Metropolis step on eps. Also a pure sampler change. See
    # eps_marginal_move! below.
    eps_mh::Bool
    use_offset::Bool
    shear_move::Bool
    collapsed::Bool
    iid_phi::Bool
    phi_da::Bool
    dir_theta::Bool
end
covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo, sh, co) =
    covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo, sh, co, false, false, false)
covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo, sh, co, ip) =
    covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo, sh, co, ip, false, false)
covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo, sh, co, ip, pd) =
    covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo, sh, co, ip, pd, false)

c_for_scale(r, phibar) = 1 / (r^2 * phibar)
# flat-prior constructors, so the 18-, 19- and 20-argument calls elsewhere still work
covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo, sh) =
    covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo, sh, false)
covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st) =
    covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, false, false, false, true, false)
covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb) =
    covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, false, false, true, false)
covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm) =
    covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, false, true, false)
covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em) =
    covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, true, false)
covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo) =
    covid4(N, M, K, Q, Dmax, a, b, c, d, g, h, sV1, sV2, al, be, tc, td, st, hb, sm, em, uo, false)


function evalulateLogLikelihood(model::covid4, state, data, info, row, col)
    @assert !isnothing(info)
    Ylast = !model.use_offset ? 0 : (col == 1 ? info["Y0_N"][row] : data["Y_NM"][row,col-1])
    Y = data["Y_NM"][row,col]
    D = state["D_NM"][row,col]
    eps = state["eps"]
    U_NK = state["U_NK"]
    V_KM = state["V_KM"]
    mu = sum(U_NK[row,:] .* V_KM[:,col])
    rate = Ylast+mu+eps
    if D == 1
        return logpdf(Poisson(rate), Y)
    else
        return logpmfOrderStatPoisson(Y,rate,D,div(D,2)+1)
    end
end

function sample_likelihood(model::covid4, mu,D,n=1)
    if D == 1
        return rand(Poisson(mu),n)
    else
        return rand(OrderStatistic(Poisson(mu),D, div(D,2)+1),n)
    end
end

function sample_prior(model::covid4,info=nothing,constantinit=nothing)
    pass = false
    # b is drawn from its own prior when it is free, so chains start dispersed in the
    # county-factor scale too rather than all at the same b.
    b_mu = model.hier_b ? sample_rate_prior() : model.b
    U_NK = rand(Gamma(model.a, 1/b_mu), model.N, model.K)
    if model.dir_theta      # columns on the simplex: normalised Gamma(a, 1) draws
        U_NK = rand(Gamma(model.a, 1.0), model.N, model.K)
        U_NK ./= sum(U_NK, dims=1)
    end
    #V_KM = rand(Gamma(model.c, 1/model.d), model.K, model.M)
    if !isnothing(constantinit)
        pass = ("V_KM" in keys(constantinit))
    end
    V_KM = zeros(model.K, model.M)
    if !pass
        @views for m in 1:model.M
            @views for k in 1:model.K
                if m == 1 || model.iid_phi
                    V_KM[k,m] = rand(Gamma(model.start_V1,1/model.start_V2))
                    #V_KM[k,m] = rand(Gamma(model.c*model.start_V+model.d,1/model.c))
                else
                    V_KM[k,m] = rand(Gamma(model.c*V_KM[k,m-1]+model.d,1/model.c))
                end
            end
        end
    end
    eps = rand(Gamma(model.g, 1/model.h))

    #sigma_N = rand(InverseGamma(model.alpha0, model.beta0), model.N)
    #sigma_M = rand(InverseGamma(model.alpha0, model.beta0), model.M)
    sigma2_beta = rand(InverseGamma(model.alpha0, model.beta0))
    sigma2_tau = rand(InverseGamma(model.alpha0, model.beta0))
    # sigma2_beta = 1
    # sigma2_tau = 1

    Beta_NQ = rand(Normal(0,sqrt(sigma2_beta)),model.N,model.Q)
    #Beta_NQ = rand(Normal(0,.01),model.N,model.Q)
    Tau_QM = zeros(model.Q, model.M)
    @views for m in 1:model.M
        @views for q in 1:model.Q
            if m == 1
                Tau_QM[q,m] = rand(Normal(model.tauc*model.start_tau+model.taud,sqrt(sigma2_tau)))
                #Tau_QM[q,m] = rand(Normal(model.tauc*model.start_tau+model.taud,.01))
            else
                Tau_QM[q,m] = rand(Normal(model.tauc*Tau_QM[q,m-1]+model.taud,sqrt(sigma2_tau)))
                #Tau_QM[q,m] = rand(Normal(model.tauc*model.start_tau+model.taud,.01))
            end
        end
    end

    let dinitp = parse(Float64, get(ENV, "DINITP", "0"))
        if dinitp > 0
            @assert 0 < dinitp < 1 "DINITP must be in (0,1), got $dinitp"
            Beta_NQ .= abs.(Beta_NQ) .+ 0.5          # both fields positively centred, so
            Tau_QM  .= abs.(Tau_QM)  .+ 0.5          # their product has a positive mean
            F = Beta_NQ * Tau_QM
            mbt = sum(F) / length(F)
            Tau_QM .*= log(dinitp / (1 - dinitp)) / max(mbt, 1e-8)
            meanp(sc) = (G = (Beta_NQ * Tau_QM) .* sc; sum(logistic.(G)) / length(G))
            lo, hi = 0.0, 1.0
            while meanp(hi) < dinitp && hi < 1e6; hi *= 2; end
            for _ in 1:60
                mid = 0.5 * (lo + hi)
                meanp(mid) < dinitp ? (lo = mid) : (hi = mid)
            end
            Tau_QM .*= 0.5 * (lo + hi)
            F = Beta_NQ * Tau_QM
            pbar = sum(logistic.(F)) / length(F)
            println("D-init: DINITP=", dinitp,
                    "  mean logit ", round(sum(F) / length(F), digits=4),
                    "  mean p ", round(pbar, digits=4),
                    "  implied mean D ", round(1 + (model.Dmax - 1) * pbar, digits=3))
        end
    end

    D_NM = 2*rand.(Binomial.(Int((model.Dmax - 1)/2), logistic.(Beta_NQ * Tau_QM))) .+ 1


    state = Dict("U_NK" => U_NK, "V_KM" => V_KM, #"R_KTS" => R_KTS,
    "eps"=>eps, "D_NM"=>D_NM, "b_mu"=>b_mu,
    "sigma2_beta"=>sigma2_beta, "sigma2_tau"=>sigma2_tau, "Beta_NQ"=>Beta_NQ, "Tau_QM"=>Tau_QM,
     "Y0_N"=>info["Y0_N"])
    return state
end

function forward_sample(model::covid4; state=nothing, info=nothing)
    if isnothing(state)
        state = sample_prior(model, info)
    end
    eps = state["eps"]
    Y0_N = state["Y0_N"]

    U_NK = state["U_NK"]
    V_KM = state["V_KM"]
    D_NM = state["D_NM"]

    Y_NM = zeros(Int, model.N, model.M)

    for m in 1:model.M
        for n in 1:model.N
            D = D_NM[n,m]
            if m == 1
                Y_NM[n,m] = rand(OrderStatistic(Poisson(Y0_N[n] + eps + sum(U_NK[n,:] .* V_KM[:,m])), D, div(D,2)+1))
            else
                Y_NM[n,m] = rand(OrderStatistic(Poisson(Y_NM[n,m-1] + eps + sum(U_NK[n,:] .* V_KM[:,m])),D, div(D,2)+1))
            end
        end 
    end

    data = Dict("Y_NM" => Y_NM)

    return data, state 
end

logbinomial(n::Integer, k::Integer) = lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)

function logprior_phi_row(model::covid4, V_KM, k, kappa)
    if model.iid_phi
        lp = model.M * (model.start_V1*log(model.start_V2) -
                        SpecialFunctions.loggamma(model.start_V1))
        @inbounds for t in 1:model.M
            ft = V_KM[k,t] / kappa
            ft > 0 || return -Inf
            lp += (model.start_V1 - 1)*log(ft) - model.start_V2*ft
        end
        return lp
    end
    @inbounds begin
        f1 = V_KM[k,1] / kappa
        lp = (model.start_V1 - 1)*log(f1) - model.start_V2*f1 -
             SpecialFunctions.loggamma(model.start_V1) + model.start_V1*log(model.start_V2)
        prev = f1
        for t in 2:model.M
            ft = V_KM[k,t] / kappa
            al = model.c*prev + model.d
            lp += al*log(model.c) - SpecialFunctions.loggamma(al) +
                  (al - 1)*log(ft) - model.c*ft
            prev = ft
        end
    end
    return lp
end

function scale_move!(model::covid4, U_NK, V_KM, b_mu, nattempt::Int)
    nacc = 0
    sd = 1 / sqrt(model.N * model.a)
    @inbounds for k in 1:model.K
        S_k = 0.0
        for i in 1:model.N; S_k += U_NK[i,k]; end
        lp_cur = logprior_phi_row(model, V_KM, k, 1.0)
        for _ in 1:nattempt
            lkap = sd * randn()
            kap = exp(lkap)
            lp_new = logprior_phi_row(model, V_KM, k, kap)
            # theta prior ratio (closed form) + phi prior ratio + Jacobian
            logalpha = (model.a - 1)*model.N*lkap - b_mu*(kap - 1)*S_k +
                       (lp_new - lp_cur) + (model.N - model.M)*lkap
            if log(rand()) < logalpha
                for i in 1:model.N; U_NK[i,k] *= kap; end
                for t in 1:model.M; V_KM[k,t] /= kap; end
                S_k *= kap
                lp_cur = lp_new
                nacc += 1
            end
        end
    end
    return nacc / (model.K * nattempt)
end

struct DUpdateWork
    cand::Vector{Int}
    jj::Vector{Int}
    tabs::Vector{Matrix{Float64}}
    logbin::Vector{Float64}
    logprobs::Vector{Float64}
    pA::Vector{Float64}
    pE::Vector{Float64}
    pB::Vector{Float64}
end

function DUpdateWork(model::covid4)
    cand = collect(1:2:model.Dmax)
    jj = [d ÷ 2 + 1 for d in cand]
    half = (model.Dmax - 1) ÷ 2
    DUpdateWork(cand, jj,
        [orderstat_grid_coefs(cand[i], jj[i]) for i in eachindex(cand)],
        [logbinomial(half, (d - 1) ÷ 2) for d in cand],
        Vector{Float64}(undef, length(cand)),
        Vector{Float64}(undef, model.Dmax + 1),
        Vector{Float64}(undef, model.Dmax + 1),
        Vector{Float64}(undef, model.Dmax + 1))
end

function update_D(model::covid4, Y, mu, p, w::DUpdateWork)
    logp   = log(p)
    log1mp = log1p(-p)
    dist   = Poisson(mu)
    C  = os_consts(dist, Y)
    F  = C.FY
    f  = C.pdfY
    lf = C.lpY

    half = (model.Dmax - 1) ÷ 2
    @inbounds for i in eachindex(w.cand)
        d = w.cand[i]
        lpmf = if d == 1
            lf
        else
            v = logpmf_orderstat_grid(F, f, d, w.jj[i], w.tabs[i], w.pA, w.pE, w.pB)
            isnan(v) ? logpmfOrderStatPoisson(Y, mu, d, w.jj[i], compute=false) : v
        end
        kk = (d - 1) >> 1
        tp   = kk > 0          ? kk * logp             : 0.0
        t1mp = (half - kk) > 0 ? (half - kk) * log1mp  : 0.0
        w.logprobs[i] = lpmf + w.logbin[i] + tp + t1mp
    end

    # Gumbel-max over the candidates. Scalar draws in order are bitwise identical to
    # rand(Gumbel(0,1), n), and `>` reproduces argmax's first-wins tie-breaking.
    best_val = -Inf
    best_i = 1
    @inbounds for i in eachindex(w.cand)
        v = w.logprobs[i] + rand(Gumbel(0, 1))
        if v > best_val
            best_val = v
            best_i = i
        end
    end
    D = w.cand[best_i]
    @assert D >= 1 && D <= model.Dmax
    return D
end


function total_loglik_eps(model::covid4, Y_NM, Y0_N, mu_NM, D_NM, eps, works)
    nt = length(works)
    acc = zeros(Float64, nt)
    @views @threads :static for m in 1:model.M
        tid = Threads.threadid()
        w = works[tid]
        s = 0.0
        @inbounds for n in 1:model.N
            Ylast = !model.use_offset ? 0 : (m == 1 ? Y0_N[n] : Y_NM[n,m-1])
            mu = Ylast + eps + mu_NM[n,m]
            D = D_NM[n,m]
            Y = Y_NM[n,m]
            dist = Poisson(mu)
            if D == 1
                s += logpdf(dist, Y)
            else
                idx = (D + 1) >> 1
                j = w.jj[idx]
                v = logpmf_orderstat_grid((C_ = os_consts(dist, Y); C_.FY), C_.pdfY, D, j,
                                          w.tabs[idx], w.pA, w.pE, w.pB)
                isnan(v) && (v = logpmfOrderStatPoisson(Y, mu, D, j, compute=false))
                s += v
            end
        end
        acc[tid] += s
    end
    return sum(acc)
end

function eps_marginal_move!(model::covid4, Y_NM, Y0_N, mu_NM, D_NM, eps, works,
                            nattempt::Int, sd::Float64)
    ll = total_loglik_eps(model, Y_NM, Y0_N, mu_NM, D_NM, eps, works)
    nacc = 0
    for _ in 1:nattempt
        lk = sd * randn()
        eps_new = eps * exp(lk)
        ll_new = total_loglik_eps(model, Y_NM, Y0_N, mu_NM, D_NM, eps_new, works)
        # Gamma(g, rate h) prior, plus the log-scale Jacobian
        lp_new = (model.g - 1)*log(eps_new) - model.h*eps_new
        lp_cur = (model.g - 1)*log(eps)     - model.h*eps
        if log(rand()) < (ll_new - ll) + (lp_new - lp_cur) + lk
            eps = eps_new; ll = ll_new; nacc += 1
        end
    end
    return eps, nacc / nattempt
end

function logprior_phi_vec(model::covid4, v::AbstractVector)
    # See logprior_phi_row: the iid prior has no chain term.
    if model.iid_phi
        lp = model.M * (model.start_V1*log(model.start_V2) -
                        SpecialFunctions.loggamma(model.start_V1))
        @inbounds for t in 1:model.M
            ft = v[t]
            ft > 0 || return -Inf
            lp += (model.start_V1 - 1)*log(ft) - model.start_V2*ft
        end
        return lp
    end
    @inbounds begin
        f1 = v[1]
        f1 > 0 || return -Inf
        lp = (model.start_V1 - 1)*log(f1) - model.start_V2*f1 -
             SpecialFunctions.loggamma(model.start_V1) + model.start_V1*log(model.start_V2)
        prev = f1
        for t in 2:model.M
            ft = v[t]
            ft > 0 || return -Inf
            al = model.c*prev + model.d
            lp += al*log(model.c) - SpecialFunctions.loggamma(al) + (al - 1)*log(ft) - model.c*ft
            prev = ft
        end
    end
    return lp
end

function shear_move!(model::covid4, U_NK, V_KM, b_mu, nattempt::Int)
    nacc = 0; ntry = 0
    thk = Vector{Float64}(undef, model.N)
    phj = Vector{Float64}(undef, model.M)
    @inbounds for j in 1:model.K, k in 1:model.K
        j == k && continue
        lp_phj_cur = logprior_phi_vec(model, view(V_KM, j, :))
        for _ in 1:nattempt
            ntry += 1
            ahi = Inf; alo = -Inf
            for t in 1:model.M
                r = V_KM[j,t] / V_KM[k,t]; r < ahi && (ahi = r)
            end
            for i in 1:model.N
                r = -U_NK[i,k] / U_NK[i,j]; r > alo && (alo = r)
            end
            (isfinite(ahi) && isfinite(alo) && ahi > alo) || continue
            a = alo + (ahi - alo) * rand()
            a *= 0.999   # stay strictly inside the cone
            for i in 1:model.N; thk[i] = U_NK[i,k] + a*U_NK[i,j]; end
            for t in 1:model.M; phj[t] = V_KM[j,t] - a*V_KM[k,t]; end
            lp_phj_new = logprior_phi_vec(model, phj)
            isfinite(lp_phj_new) || continue
            lpt = 0.0
            for i in 1:model.N
                lpt += (model.a - 1)*(log(thk[i]) - log(U_NK[i,k])) - b_mu*(thk[i] - U_NK[i,k])
            end
            if log(rand()) < lpt + (lp_phj_new - lp_phj_cur)
                for i in 1:model.N; U_NK[i,k] = thk[i]; end
                for t in 1:model.M; V_KM[j,t] = phj[t]; end
                lp_phj_cur = lp_phj_new
                nacc += 1
            end
        end
    end
    return nacc / max(ntry, 1)
end

# Univariate slice sampler (Neal 2003, stepping out then shrinkage) on a log density.
function slice1d(logf, x0::Float64, w::Float64; maxsteps::Int=20)
    f0 = logf(x0)
    isfinite(f0) || return x0
    logy = f0 + log(rand())
    L = x0 - w * rand(); R = L + w
    j = floor(Int, maxsteps * rand()); kk = maxsteps - 1 - j
    while j > 0 && logf(L) > logy; L -= w; j -= 1; end
    while kk > 0 && logf(R) > logy; R += w; kk -= 1; end
    while true
        x1 = L + rand() * (R - L)
        logf(x1) > logy && return x1
        x1 < x0 ? (L = x1) : (R = x1)
    end
end

const SLICE_W = 0.2
# theta_{n,k} | S, D, phi, eps with the thinning integrated out; updates U_NK and G_NM in place.
function theta_slice!(model::covid4, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, G_NM, eps_th::Float64, b_mu::Float64)
    N, M, K = model.N, model.M, model.K
    off(n, m) = !model.use_offset ? 0.0 : Float64(m == 1 ? Y0_N[n] : Y_NM[n,m-1])

    # --- theta_{n,k}
    @views Threads.@threads :static for n in 1:N
        @inbounds for k in 1:K
            t0 = U_NK[n,k]
            function lf_theta(x)
                t = exp(x)
                lp = model.a * x - b_mu * t
                dlt = t - t0
                ll = 0.0
                for m in 1:M
                    mu = off(n, m) + eps_th + G_NM[n,m] + dlt * V_KM[k,m]
                    mu > 0 || return -Inf
                    ll += S_NM[n,m] * log(mu) - D_NM[n,m] * mu
                end
                lp + ll
            end
            x1 = slice1d(lf_theta, t0 > 0 ? log(t0) : log(1e-8), SLICE_W)
            t1 = exp(x1)
            U_NK[n,k] = t1
            dlt = t1 - t0
            for m in 1:M
                G_NM[n,m] += dlt * V_KM[k,m]
            end
        end
    end
    return nothing
end

# Slice sampling on a bounded interval (L, R) that contains x0: shrinkage only, no
# stepping out. Valid because the initial bracket is the whole support.
function slice_bounded(logf, x0::Float64, L::Float64, R::Float64)
    logy = logf(x0) + log(rand())
    while true
        x1 = L + rand() * (R - L)
        logf(x1) > logy && return x1
        x1 < x0 ? (L = x1) : (R = x1)
    end
end

function theta_simplex!(model::covid4, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, G_NM, eps_th::Float64)
    N, M, K = model.N, model.M, model.K
    off(n, m) = !model.use_offset ? 0.0 : Float64(m == 1 ? Y0_N[n] : Y_NM[n,m-1])
    a = model.a
    npairs = N ÷ 2
    for k in 1:K, _ in 1:2
        perm = randperm(N)
        @views Threads.@threads :static for j in 1:npairs
            i = perm[2j-1]; i2 = perm[2j]
            u = U_NK[i,k]; v = U_NK[i2,k]
            function lf_pair(dlt)
                x = u - dlt; y = v + dlt
                (x > 0 && y > 0) || return -Inf
                lp = (a - 1) * (log(x) + log(y))
                ll = 0.0
                @inbounds for m in 1:M
                    phi = V_KM[k,m]
                    mu1 = off(i, m) + eps_th + G_NM[i,m] - dlt * phi
                    mu2 = off(i2, m) + eps_th + G_NM[i2,m] + dlt * phi
                    (mu1 > 0 && mu2 > 0) || return -Inf
                    ll += S_NM[i,m] * log(mu1) - D_NM[i,m] * mu1 + S_NM[i2,m] * log(mu2) - D_NM[i2,m] * mu2
                end
                lp + ll
            end
            dlt = slice_bounded(lf_pair, 0.0, -v, u)
            U_NK[i,k] = u - dlt; U_NK[i2,k] = v + dlt
            @inbounds for m in 1:M
                G_NM[i,m] -= dlt * V_KM[k,m]; G_NM[i2,m] += dlt * V_KM[k,m]
            end
        end
    end
    return nothing
end

function phi_scale_move!(model::covid4, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, eps::Float64)
    N, M, K = model.N, model.M, model.K
    off(n, m) = !model.use_offset ? 0.0 : Float64(m == 1 ? Y0_N[n] : Y_NM[n,m-1])
    G_NM = U_NK * V_KM
    nt = Threads.nthreads()
    part = zeros(Float64, nt)
    row = Vector{Float64}(undef, M)
    for k in 1:K
        row .= V_KM[k, :]
        function lf_scale(x)
            kap = exp(x)
            lp = logprior_phi_vec(model, kap .* row)
            isfinite(lp) || return -Inf
            fill!(part, 0.0)
            @views Threads.@threads :static for m in 1:M
                acc = 0.0
                @inbounds for n in 1:N
                    g = U_NK[n,k] * row[m]
                    mu = off(n, m) + eps + G_NM[n,m] + (kap - 1) * g
                    acc += S_NM[n,m] * log(mu) - D_NM[n,m] * mu
                end
                part[Threads.threadid()] += acc
            end
            lp + sum(part) + M * x
        end
        x1 = slice1d(lf_scale, 0.0, 0.1)
        kap = exp(x1)
        @inbounds for m in 1:M
            G_NM[:, m] .+= (kap - 1) .* U_NK[:, k] .* row[m]
            V_KM[k, m] = kap * row[m]
        end
    end
    return nothing
end

function phi_group_move!(model::covid4, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, eps::Float64)
    N, M, K = model.N, model.M, model.K
    off(n, m) = !model.use_offset ? 0.0 : Float64(m == 1 ? Y0_N[n] : Y_NM[n,m-1])
    G_NM = U_NK * V_KM
    # smooth multiplicative basis: cosines of order 1..J on [0, 1] (order 1 ~ tilt, 2 ~
    # curvature, higher orders reshape the wave more locally), each mean-zero
    basis = [[cos(j * pi * (t - 0.5) / M) for t in 1:M] for j in 1:PHI_GROUP_J[]]
    nt = Threads.nthreads(); part = zeros(Float64, nt)
    row = Vector{Float64}(undef, M); newrow = Vector{Float64}(undef, M)
    for k in 1:K, g in basis
        row .= V_KM[k, :]
        # entries that underflowed to 0.0 (Gamma draws with shape ~d) have no finite log
        # prior; the gamma-Markov chain keeps such tails tiny anyway, so floor them.
        @inbounds for t in 1:M; row[t] = max(row[t], 1e-200); end
        sumg = sum(g)
        function lf(a)
            @inbounds for t in 1:M; newrow[t] = row[t] * exp(a * g[t]); end
            lp = logprior_phi_vec(model, newrow)
            isfinite(lp) || return -Inf
            fill!(part, 0.0)
            @views Threads.@threads :static for m in 1:M
                d = newrow[m] - row[m]
                acc = 0.0
                @inbounds for n in 1:N
                    mu = off(n, m) + eps + G_NM[n,m] + U_NK[n,k] * d
                    acc += S_NM[n,m] * log(mu) - D_NM[n,m] * mu
                end
                part[Threads.threadid()] += acc
            end
            lp + sum(part) + a * sumg
        end
        a1 = slice1d(lf, 0.0, 0.05)
        @inbounds for t in 1:M
            nv = row[t] * exp(a1 * g[t]); d = nv - row[t]
            V_KM[k, t] = nv
            for n in 1:N; G_NM[n,t] += U_NK[n,k] * d; end
        end
    end
    return nothing
end

function collapsed_update!(model::covid4, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, eps::Float64, b_mu::Float64)
    N, M, K = model.N, model.M, model.K
    G_NM = U_NK * V_KM
    off(n, m) = !model.use_offset ? 0.0 : Float64(m == 1 ? Y0_N[n] : Y_NM[n,m-1])
    # `eps` is reassigned below; closures capturing a reassigned local get a Core.Box and
    # dynamic dispatch in the innermost loop, so each stage binds it to a fresh name.
    eps_th = eps
    model.dir_theta ? theta_simplex!(model, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, G_NM, eps_th) :
                      theta_slice!(model, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, G_NM, eps_th, b_mu)
    if model.dir_theta
        phi_scale_move!(model, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, eps_th)
        G_NM .= U_NK * V_KM
    end
    if PHI_GROUP[]
        phi_group_move!(model, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, eps_th)
        G_NM .= U_NK * V_KM
    end

    # --- eps (one scalar; the N*M sum is threaded)
    nt = Threads.nthreads()
    part = zeros(Float64, nt)
    function lf_eps(x)
        e = exp(x)
        fill!(part, 0.0)
        @views Threads.@threads :static for m in 1:M
            acc = 0.0
            @inbounds for n in 1:N
                mu = off(n, m) + e + G_NM[n,m]
                acc += S_NM[n,m] * log(mu) - D_NM[n,m] * mu
            end
            part[Threads.threadid()] += acc
        end
        model.g * x - model.h * e + sum(part)
    end
    eps_new = exp(slice1d(lf_eps, log(eps_th), SLICE_W))

    c, d = model.c, model.d
    for parity in (1, 0)
        @views Threads.@threads :static for m in (1 + parity):2:M
            @inbounds for k in 1:K
                t0 = V_KM[k,m]
                iid = model.iid_phi
                shape_own = (m == 1 || iid) ? model.start_V1 : c * V_KM[k,m-1] + d
                rate_own  = (m == 1 || iid) ? model.start_V2 : c
                vnext = m < M ? V_KM[k,m+1] : 0.0
                function lf_phi(x)
                    t = exp(x)
                    lp = shape_own * x - rate_own * t
                    if m < M && !iid
                        sh = c * t + d
                        lp += sh * log(c) - SpecialFunctions.loggamma(sh) + (sh - 1) * log(vnext)
                    end
                    dlt = t - t0
                    ll = 0.0
                    for n in 1:N
                        mu = off(n, m) + eps_new + G_NM[n,m] + dlt * U_NK[n,k]
                        mu > 0 || return -Inf
                        ll += S_NM[n,m] * log(mu) - D_NM[n,m] * mu
                    end
                    lp + ll
                end
                x1 = slice1d(lf_phi, t0 > 0 ? log(t0) : log(1e-8), SLICE_W)
                t1 = exp(x1)
                V_KM[k,m] = t1
                dlt = t1 - t0
                for n in 1:N
                    G_NM[n,m] += dlt * U_NK[n,k]
                end
            end
        end
    end
    return eps_new
end

function backward_sample(model::covid4, data, state, mask=nothing; skipupdate=nothing)
    #some housekeeping
    Y_NM = copy(data["Y_NM"])
    U_NK = copy(state["U_NK"])
    V_KM = copy(state["V_KM"])
    Beta_NQ = copy(state["Beta_NQ"])
    Tau_QM = copy(state["Tau_QM"])
    D_NM = Int.(copy(state["D_NM"]))
    sigma2_beta = copy(state["sigma2_beta"])
    sigma2_tau = copy(state["sigma2_tau"])

    eps = copy(state["eps"])
    b_mu = model.hier_b ? copy(state["b_mu"])::Float64 : model.b

    Y0_N = copy(state["Y0_N"])

    skip_tp = !isnothing(skipupdate) && ("U_NK" in skipupdate)
    scale_acc = 0.0
    # Loop over the non-zeros in Y_NM and allocate
    nt = Threads.nthreads()
    sum_noise_thr  = zeros(Float64, nt)
    Y_NK_thr = [zeros(Int, model.N, model.K) for _ in 1:nt]
    Y_MK_thr = [zeros(Int, model.M, model.K) for _ in 1:nt]
    P_K_thr = [zeros(Float64, model.K + 2) for _ in 1:nt]
    ykbuf_thr = [zeros(Int, model.K + 2) for _ in 1:nt]
    S_NM = model.collapsed ? Matrix{Int}(undef, model.N, model.M) : Matrix{Int}(undef, 0, 0)
    if !skip_tp
    @views @threads :static for n in 1:model.N
        @views for m in 1:model.M
            tid = Threads.threadid()
            Ylast = !model.use_offset ? 0 : (m == 1 ? Y0_N[n] : Y_NM[n,m-1])
            P_K = P_K_thr[tid]
            @inbounds begin
                @simd for k in 1:model.K
                    P_K[k] =  U_NK[n,k] * V_KM[k,m]
                end
                P_K[model.K+1] = Ylast
                P_K[model.K+2] = eps
            end
            mu = sum(P_K)
            D = D_NM[n,m]; j = div(D,2) + 1
            if !isnothing(mask)
                if mask[n,m] == 1
                    Y_NM[n,m] = rand(OrderStatistic(Poisson(mu), D, j))
                end
            end
            Z = sampleSumGivenOrderStatistic(Y_NM[n, m], D, j, Poisson(mu))
            model.collapsed && (S_NM[n,m] = Z)
            if (!model.collapsed || model.phi_da) && Z > 0
                y_k = thin_multinomial!(ykbuf_thr[tid], Z, P_K, model.K + 2)
                @inbounds begin
                    sum_noise_thr[tid]  += y_k[model.K+2]
                end
                @inbounds for k in 1:model.K
                    Y_NK_thr[tid][n, k] += y_k[k]
                    Y_MK_thr[tid][m, k] += y_k[k]
                end
            end
        end
    end

    sum_noise  = sum(sum_noise_thr)
    Y_NK  = sum(Y_NK_thr)
    Y_MK  = sum(Y_MK_thr)

    # D_NM as Float64 once, so the two products it enters below go through BLAS instead
    # of a generic mixed Int/Float fallback.
    Df_NM = Float64.(D_NM)

    if model.collapsed && !model.phi_da
        eps = collapsed_update!(model, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, eps, b_mu)
        if model.hier_b
            b_mu = sample_rate_hyper(U_NK, model.a)
        end
    else
    theta_last = model.collapsed && model.phi_da   # theta by the collapsed slice step, after phi
    if !theta_last
    DV_NK = Df_NM * transpose(V_KM)
    @views for k in 1:model.K
        @views for n in 1:model.N
            post_rate = b_mu + DV_NK[n,k]
            post_shape = model.a + Y_NK[n,k]
            U_NK[n, k] = rand(Gamma(post_shape, 1/post_rate))
        end
    end

    # population rate for theta | - : conjugate, and the whole of the hierarchical variant
    if model.hier_b
        b_mu = sample_rate_hyper(U_NK, model.a)
    end
    end

    #update noise term
    post_shape = model.g + sum_noise
    post_rate = model.h + sum(D_NM)
    eps = rand(Gamma(post_shape, 1/post_rate))

    #update time factors
    C1_KM = transpose(U_NK) * Df_NM

    # l_KM holds CRT/binomial counts, so it is integer-valued; it used to be a Float64
    # matrix, which forced the CRT count through a float and back.
    l_KM = zeros(Int, model.K, model.M+1)
    q_KM = zeros(model.K,model.M+1)

    #backward pass (skipped under the iid prior: no chain to pass information along)
    @views for m in (model.iid_phi ? (2:1) : (model.M:-1:2))
        @views for k in 1:model.K
            q_KM[k,m] = log(1 + (C1_KM[k,m]/model.c) + q_KM[k,m+1])

            temp = sampleCRTlecam(Y_MK[m,k] + l_KM[k,m+1], model.c*V_KM[k,m-1] + model.d)

            l_KM[k,m] = rand(Binomial(temp, model.c*V_KM[k,m-1]/(model.c*V_KM[k,m-1] + model.d)))
        end
    end
    
    @assert sum(l_KM[:,model.M+1]) == 0 && sum(q_KM[:,model.M+1]) == 0
    #forward pass
    @views for m in 1:model.M
        @views for k in 1:model.K
            if m == 1 || model.iid_phi
                V_KM[k,m] = rand(Gamma(model.start_V1 + Y_MK[m,k] + l_KM[k,m+1], 1/(model.start_V2 + C1_KM[k,m] + model.c*q_KM[k,m+1])))
            else
                V_KM[k,m] = rand(Gamma(model.d + model.c*V_KM[k,m-1] + Y_MK[m,k] + l_KM[k,m+1], 1/(model.c + C1_KM[k,m] + model.c*q_KM[k,m+1])))
            end 
        end 
    end 
    if theta_last
        G_NM = U_NK * V_KM
        model.dir_theta ? theta_simplex!(model, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, G_NM, eps) :
                          theta_slice!(model, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, G_NM, eps, b_mu)
        model.dir_theta && phi_scale_move!(model, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, eps)
        PHI_GROUP[] && phi_group_move!(model, Y_NM, Y0_N, S_NM, D_NM, U_NK, V_KM, eps)
        if model.hier_b
            b_mu = sample_rate_hyper(U_NK, model.a)
        end
    end
    end # collapsed / thinning branch
    
    scale_acc = (model.scale_move && !model.dir_theta) ? scale_move!(model, U_NK, V_KM, b_mu, 10) : 0.0
    end # skip_tp

    #Polya-gamma augmentation to update D, Beta and Tau
    if isnothing(skipupdate) || !("D_NM" in skipupdate)
        # inside the branch: with D pinned none of this is needed, and mu_NM alone is an
        # N x M x K product over 900k cells.
        mu_NM = U_NK * V_KM
        F_NM = Beta_NQ * Tau_QM
        W_NM = zeros(Float64, model.N, model.M)
        p_NM = logistic.(F_NM)
        bpg = (model.Dmax - 1) ÷ 2
        pg_devroye = bpg >= 1 && bpg < 13
        # Threaded over m with n inner, which is the order the previous flat idx loop ran
        # in, so a single-threaded run consumes the RNG stream identically.
        @views @threads :static for m in 1:model.M
            w = DUpdateWork(model)
            @views for n in 1:model.N
                Ylast = !model.use_offset ? 0 : (m == 1 ? Y0_N[n] : Y_NM[n,m-1])
                mu = Ylast + eps + mu_NM[n,m]

                D_NM[n,m] = update_D(model, Y_NM[n,m], mu, p_NM[n,m], w)
                W_NM[n,m] = pg_devroye ? rand_pgdevroye(bpg, F_NM[n,m], Random.default_rng()) :
                                         rand(PolyaGammaHybridSampler((model.Dmax - 1)/2, F_NM[n,m]))
            end
        end


        c0 = (model.Dmax - 1)/4
        Kap_NM = Matrix{Float64}(undef, model.N, model.M)
        Wt_MN  = Matrix{Float64}(undef, model.M, model.N)
        Kapt_MN = Matrix{Float64}(undef, model.M, model.N)
        @views @threads :static for m in 1:model.M
            @inbounds for n in 1:model.N
                kap = (D_NM[n,m] - 1)/2 - c0
                Kap_NM[n,m] = kap
                Kapt_MN[m,n] = kap
                Wt_MN[m,n] = W_NM[n,m]
            end
        end

        lam_own  = 1/sigma2_tau
        lam_next = model.tauc^2 / sigma2_tau
        chol_M   = Vector{Cholesky{Float64,Matrix{Float64}}}(undef, model.M)
        rhsbase_QM = Matrix{Float64}(undef, model.Q, model.M)
        BW_NQ_thr = [Matrix{Float64}(undef, model.N, model.Q) for _ in 1:nt]
        @views @threads :static for m in 1:model.M
            BW_NQ = BW_NQ_thr[Threads.threadid()]
            @inbounds for q in 1:model.Q
                @simd for n in 1:model.N
                    BW_NQ[n,q] = Beta_NQ[n,q] * W_NM[n,m]
                end
            end
            A_QQ = Matrix{Float64}(undef, model.Q, model.Q)
            mul!(A_QQ, transpose(BW_NQ), Beta_NQ)
            lam = m == model.M ? lam_own : lam_own + lam_next
            @inbounds for q in 1:model.Q
                A_QQ[q,q] += lam
            end
            chol_M[m] = cholesky!(Symmetric(A_QQ))
            mul!(view(rhsbase_QM, :, m), transpose(Beta_NQ), view(Kap_NM, :, m))
        end

        rhs_Q = Vector{Float64}(undef, model.Q)
        z_Q   = Vector{Float64}(undef, model.Q)
        if TAU_NAIVE[]
            @views for m in 1:model.M
                A = transpose(Beta_NQ) * (W_NM[:, m] .* Beta_NQ) + (m == model.M ? lam_own : lam_own + lam_next) * I
                r = transpose(Beta_NQ) * Kap_NM[:, m]
                for q in 1:model.Q
                    tprev = m == 1 ? model.start_tau : Tau_QM[q,m-1]
                    r[q] += lam_own * (model.taud + model.tauc*tprev)
                    m < model.M && (r[q] += (model.tauc/sigma2_tau) * (Tau_QM[q,m+1] - model.taud))
                end
                Sig = Symmetric(inv(Matrix(A)))
                Tau_QM[:, m] = rand(MvNormal(Sig * r, Sig))
            end
        end
        @views for m in (TAU_NAIVE[] ? (1:0) : (1:model.M))
            @inbounds for q in 1:model.Q
                tprev = m == 1 ? model.start_tau : Tau_QM[q,m-1]
                r = rhsbase_QM[q,m] + lam_own * (model.taud + model.tauc*tprev)
                if m < model.M
                    r += (model.tauc/sigma2_tau) * (Tau_QM[q,m+1] - model.taud)
                end
                rhs_Q[q] = r
            end
            Fc = chol_M[m]
            ldiv!(Fc, rhs_Q)              # rhs_Q <- A^{-1} rhs, the posterior mean
            randn!(z_Q)
            ldiv!(Fc.U, z_Q)
            @inbounds for q in 1:model.Q
                Tau_QM[q,m] = rhs_Q[q] + z_Q[q]
            end
        end

        TW_QM_thr  = [Matrix{Float64}(undef, model.Q, model.M) for _ in 1:nt]
        An_QQ_thr  = [Matrix{Float64}(undef, model.Q, model.Q) for _ in 1:nt]
        rhs_n_thr  = [Vector{Float64}(undef, model.Q) for _ in 1:nt]
        z_Q_thr    = [Vector{Float64}(undef, model.Q) for _ in 1:nt]
        @views @threads :static for n in 1:model.N
            tid = Threads.threadid()
            TW_QM  = TW_QM_thr[tid]
            An_QQ  = An_QQ_thr[tid]
            rhs_n  = rhs_n_thr[tid]
            # Wt_MN[:,n] is county n's weights contiguously; W_NM[n,:] would be a
            # stride-N walk of a 7 MB matrix, once per county.
            @inbounds for m in 1:model.M
                wnm = Wt_MN[m,n]
                @simd for q in 1:model.Q
                    TW_QM[q,m] = Tau_QM[q,m] * wnm
                end
            end
            kbuf_M = view(Kapt_MN, :, n)
            mul!(An_QQ, TW_QM, transpose(Tau_QM))
            @inbounds for q in 1:model.Q
                An_QQ[q,q] += 1/sigma2_beta
            end
            mul!(rhs_n, Tau_QM, kbuf_M)
            Fc = cholesky!(Symmetric(An_QQ))
            ldiv!(Fc, rhs_n)              # rhs_n <- A^{-1} rhs, the posterior mean
            z = z_Q_thr[tid]
            randn!(z)
            ldiv!(Fc.U, z)
            @inbounds for q in 1:model.Q
                Beta_NQ[n,q] = rhs_n[q] + z[q]
            end
        end

        mu1 = model.tauc*model.start_tau + model.taud
        sse = sum((Tau_QM[:,1] .- mu1).^2)

        for m in 2:model.M
            sse += sum((Tau_QM[:,m] .- model.taud .-
                        model.tauc*Tau_QM[:,m-1]).^2)
        end

        sigma2_tau = rand(InverseGamma(
            model.alpha0 + model.Q*model.M/2,
            model.beta0 + sse/2
        ))


        sigma2_beta = rand(InverseGamma(
            model.alpha0 + (model.Q*model.N)/2,
            model.beta0 + sum(Beta_NQ.^2)/2
        ))
    end

    shear_acc = model.shear_move ? shear_move!(model, U_NK, V_KM, b_mu, 4) : 0.0

    eps_acc = 0.0
    if model.eps_mh
        works = [DUpdateWork(model) for _ in 1:nt]
        muNM = U_NK * V_KM
        eps, eps_acc = eps_marginal_move!(model, Y_NM, Y0_N, muNM, D_NM, eps, works, 4, 0.15)
    end

    state = Dict("U_NK" => U_NK, "V_KM" => V_KM, "eps" => eps, "b_mu" => b_mu,
    "scale_acc" => scale_acc, "eps_acc" => eps_acc, "shear_acc" => shear_acc,
    "D_NM"=>D_NM, "Tau_QM"=>Tau_QM, "Beta_NQ"=>Beta_NQ,
     "sigma2_beta"=>sigma2_beta, "sigma2_tau"=>sigma2_tau,
    "Y0_N"=>Y0_N,)
    #"Y_NMKplus2"=>Y_NMKplus2)
    return data, state
end

#forecasting code 

function predict(model::covid4, state, info, n, m, Ylast)
    eps = state["eps"]
    U_NK = state["U_NK"]
    V_KM = state["V_KM"]
    D_NM = state["D_NM"]
    return rand(OrderStatistic(Poisson(Ylast + eps + sum(U_NK[n,:] .* V_KM[:,m])), D_NM[n,m],div(D_NM[n,m],2)+1))
end

function predict_x(model::covid4, state, info, n, mstart, Ystart, x)
    result = zeros(x)
    Ylast = Ystart
    m = mstart + 1
    for i in 1:length(result)
        result[i] = predict(model, state, info, n, m, Ylast)
        m += 1
        Ylast = result[i]
    end
    return result
end


function forecast(model::covid4, state, data, info, Ti)
    @assert !model.iid_phi "forecast() propagates the gamma-Markov chain; under iid_phi the \
                            model has no temporal prior to extrapolate with"
    lastgamma = state["V_KM"][:,end]
    forecastGamma_KTi = zeros(model.K, Ti)
    for i in 1:Ti
        forecastGamma_KTi[:,i] = rand.(Gamma.(model.c*lastgamma .+ model.d, 1/model.c))
        lastgamma = copy(forecastGamma_KTi[:,i])
    end 
    Ylast = data["Y_NM"][:,end]

    mu_NTi = state["U_NK"] * forecastGamma_KTi

    Y_NTi = zeros(model.N,Ti)
    for i in 1:Ti
        mu = Ylast .+ state["eps"] .+ mu_NTi[:,i]
        Y_NTi[:,i] = rand.(OrderStatistic.(Poisson.(mu), model.D, model.j))
        Ylast = copy(Y_NTi[:,i])
    end
    return Y_NTi
end