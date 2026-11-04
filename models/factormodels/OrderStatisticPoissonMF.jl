include("../../helper/MatrixMF.jl")
include("../../helper/OrderStatsSampling.jl")
include("../../helper/PoissonOrderPMF.jl")
using Distributions
using LinearAlgebra
using Base.Threads

struct OrderStatisticPoissonMF <: MatrixMF
    N::Int64
    M::Int64
    K::Int64
    a::Float64
    b::Float64
    c::Float64
    d::Float64
    Dmax::Int64
    type::Int64 #1 is min, 2 is median, 3 is max
    p::Float64
end

logbinomial(n::Integer, k::Integer) = lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)

# Per-cell candidate log-likelihoods, fused across all candidate D. Fills llik.
#
# Replaces, per cell, one incomplete-gamma (cdf), one pdf and one lgamma (logpdf)
# with the Poisson recurrence f(k) = f(k-1)*mu/k from f(0) = exp(-mu): one exp, one
# log and Y multiplies, which also yields F(Y-1) and the survival S(Y) = 1-F(Y-1)-f(Y)
# with no special functions. The recurrence is MORE accurate than the incomplete
# gamma near Y ~ mu (max error 5e-11 vs 6e-6 against 256-bit BigFloat on the NB
# data), so this is a precision gain as well as a speed one. The power buffers and
# the outer product pA[a]*pB[b] are then built once and shared by every candidate,
# instead of being rebuilt inside each candidate's grid call. Measured 3.3-3.7x on
# the D-update at Dmax = 9 across all four Section 6.3 datasets, identical
# log-probabilities to ~1e-13 where the old path was itself accurate.
#
# S(Y) = 1-F(Y-1)-f(Y) loses precision when Y is far above mu (S tiny); it is then
# recomputed by summing the forward tail f(Y+1)+f(Y+2)+..., which is exact and
# cheap because those terms decay geometrically.
@inline function _cell_lliks_fused!(llik::Vector{Float64}, Y::Int, mu::Float64,
                                    cands::Vector{Int}, ranks::Vector{Int},
                                    T::Vector{Matrix{Float64}}, Dmax::Int,
                                    pA::Vector{Float64}, pE::Vector{Float64},
                                    pB::Vector{Float64}, P::Vector{Float64})
    f0 = exp(-mu)
    fY = f0; FYm1 = 0.0
    @inbounds for k in 1:Y
        FYm1 += fY
        fY *= mu / k
    end
    S1 = 1.0 - FYm1 - fY
    # Recompute S by forward summation only when 1 - F has actually lost precision:
    # relative error of the subtraction is eps/S, so at S >= 1e-3 it is <= 2e-13.
    # (A 0.5 threshold fired on half of all cells and cost 30-50 iterations each --
    # measured as 17.6 us of a 46 us D-update.) Below 1e-3, Y >> mu and the tail
    # decays fast, so the sum is short.
    if S1 < 1e-3
        S1 = 0.0; g = fY
        @inbounds for k in (Y+1):(Y+2000)
            g *= mu / k
            S1 += g
            g < 1e-17 * S1 && break
        end
    end
    logfY = Y * log(mu) - mu - _LF[Y+1]
    pA[1] = 1.0; pE[1] = 1.0; pB[1] = 1.0
    @inbounds for k in 1:Dmax
        pA[k+1] = pA[k] * FYm1; pE[k+1] = pE[k] * fY; pB[k+1] = pB[k] * S1
    end
    W = Dmax + 1
    rmax = ranks[end]; bmax = Dmax - ranks[1]    # widest a-range and b-range over candidates
    @inbounds for b in 0:bmax, a in 0:(rmax-1)
        P[a+1 + W*b] = pA[a+1] * pB[b+1]
    end
    @inbounds for c in 1:length(cands)
        d = cands[c]; r = ranks[c]
        if d == 1
            llik[c] = logfY; continue
        end
        Tc = T[c]; s = 0.0
        for b in 0:(d-r)
            pB[b+1] == 0.0 && continue
            for a in 0:(r-1)
                pA[a+1] == 0.0 && break
                e = d - a - b; e < 1 && continue
                s += Tc[a+1, b+1] * P[a+1 + W*b] * pE[e+1]
            end
        end
        if s > 0.0
            llik[c] = log(s)
        else
            # underflow: redo this candidate in log space. Only reached when f(Y)
            # is tiny (deep tail), so the cost is irrelevant.
            lF = FYm1 > 0.0 ? log(FYm1) : -Inf
            lS = S1 > 0.0 ? log(S1) : -Inf
            m = -Inf
            for b in 0:(d-r), a in 0:(r-1)
                e = d - a - b; e < 1 && continue
                t = log(Tc[a+1, b+1]) + a*lF + e*logfY + b*lS
                t > m && (m = t)
            end
            if isfinite(m)
                acc = 0.0
                for b in 0:(d-r), a in 0:(r-1)
                    e = d - a - b; e < 1 && continue
                    acc += exp(log(Tc[a+1, b+1]) + a*lF + e*logfY + b*lS - m)
                end
                llik[c] = m + log(acc)
            else
                llik[c] = -Inf
            end
        end
    end
    return nothing
end

# Everything about the D-update that depends only on (Dmax, type, p) -- the candidate
# set, ranks, grid coefficient tables and prior log-probabilities -- is built once per
# process and cached. Rebuilding the tables per sweep cost ~216 loggamma calls at
# Dmax = 9, about 40% of the fused kernel's own time.
const _DSETUP = Dict{Tuple{Int,Int,Float64},
                     NamedTuple{(:cands,:ranks,:T,:base),
                                Tuple{Vector{Int},Vector{Int},Vector{Matrix{Float64}},Vector{Float64}}}}()
function _dsetup(Dmax::Int, type::Int, p::Float64)
    get!(_DSETUP, (Dmax, type, p)) do
        cands = type == 2 ? collect(1:2:Dmax) : collect(1:Dmax)
        ranks = [type == 1 ? 1 : (type == 2 ? div(d,2)+1 : d) for d in cands]
        if type == 2
            n = div(Dmax-1, 2)
            base = [logbinomial(n, k) + k*log(p) + (n-k)*log(1-p) for k in 0:n]
        else
            base = [logbinomial(Dmax-1, d-1) + (d-1)*log(p) + (Dmax-d)*log(1-p) for d in cands]
        end
        T = [d == 1 ? zeros(0,0) : orderstat_grid_coefs(d, r) for (d, r) in zip(cands, ranks)]
        (cands=cands, ranks=ranks, T=T, base=base)
    end
end

# Per-cell work as a top-level function with every input passed explicitly. A closure
# here captured a dozen variables, and Julia boxes captured variables it cannot prove
# constant, dropping the whole body to dynamic dispatch -- measured as a 2-3x loss.
@inline function _dupdate_cell!(tot::Vector{Float64}, llik::Vector{Float64}, Y::Int, mu::Float64,
                                cands::Vector{Int}, ranks::Vector{Int}, T::Vector{Matrix{Float64}},
                                Dmax::Int, pA::Vector{Float64}, pE::Vector{Float64},
                                pB::Vector{Float64}, P::Vector{Float64})
    nc = length(cands)
    if mu > 600.0 || Y > _LF_MAX || !(mu > 0.0)
        dist = Poisson(mu); FY = cdf(dist, Y); pdfY = pdf(dist, Y); lpY = logpdf(dist, Y)
        @inbounds for c in 1:nc
            d = cands[c]; r = ranks[c]
            if d == 1; llik[c] = lpY; continue; end
            v = logpmf_orderstat_grid(FY, pdfY, d, r, T[c], pA, pE, pB, lpY)
            if isnan(v)
                v = Distributions.logdiffcdf(_os_unif(d, r), FY, FY - pdfY)
                (isinf(v) || isnan(v)) && (v = logprobOrderStatisticPoisson(Y, mu, d, r))
            end
            llik[c] = v
        end
    else
        _cell_lliks_fused!(llik, Y, mu, cands, ranks, T, Dmax, pA, pE, pB, P)
    end
    @inbounds for c in 1:nc; tot[c] += llik[c]; end
    return nothing
end

function update_D_fused(model::OrderStatisticPoissonMF, Y_NM, mu_NM)
    st = _dsetup(model.Dmax, model.type, model.p)
    cands = st.cands; ranks = st.ranks; T = st.T; base = st.base
    nc = length(cands)
    nt = Threads.nthreads()
    tot_thr = [zeros(nc) for _ in 1:nt]
    llik_thr = [zeros(nc) for _ in 1:nt]
    pA_thr = [zeros(model.Dmax+1) for _ in 1:nt]
    pE_thr = [zeros(model.Dmax+1) for _ in 1:nt]
    pB_thr = [zeros(model.Dmax+1) for _ in 1:nt]
    P_thr  = [zeros((model.Dmax+1)^2) for _ in 1:nt]
    NM = model.N * model.M
    if nt == 1
        tot = tot_thr[1]; llik = llik_thr[1]
        pA = pA_thr[1]; pE = pE_thr[1]; pB = pB_thr[1]; P = P_thr[1]
        @inbounds for idx in 1:NM
            n = div(idx-1, model.M) + 1; m = mod(idx-1, model.M) + 1
            _dupdate_cell!(tot, llik, Y_NM[n,m], mu_NM[n,m], cands, ranks, T, model.Dmax, pA, pE, pB, P)
        end
    else
        @threads for idx in 1:NM
            tid = Threads.threadid()
            n = div(idx-1, model.M) + 1; m = mod(idx-1, model.M) + 1
            _dupdate_cell!(tot_thr[tid], llik_thr[tid], Y_NM[n,m], mu_NM[n,m], cands, ranks, T,
                           model.Dmax, pA_thr[tid], pE_thr[tid], pB_thr[tid], P_thr[tid])
        end
    end
    logprobs = reduce(+, tot_thr) .+ base
    idx = argmax(rand(Gumbel(0,1), nc) .+ logprobs)
    return cands[idx]
end

function evalulateLogLikelihood(model::OrderStatisticPoissonMF, state, data, info, row, col)
    Y = data["Y_NM"][row,col]
    mu = dot(state["U_NK"][row,:], state["V_KM"][:,col])
    D = state["D"]
    if model.type == 1
        j = 1
    elseif model.type == 2
        j = div(D,2) + 1
    else
        j = D
    end
    return logpmfOrderStatPoisson(Y,mu,D,j)
end

function sample_prior(model::OrderStatisticPoissonMF,info=nothing)
    dhyper = sample_rate_prior()   # hierarchical Gamma rate for V
    #U_NK = rand(Gamma(model.a, 1/model.b), model.N, model.K)
    U_NK = rand(Dirichlet(fill(model.a, model.N)), model.K)
    V_KM = rand(Gamma(model.c, 1/dhyper), model.K, model.M)
    if model.type == 2
        D = 2*rand(Binomial(Int((model.Dmax - 1)/2), model.p)) + 1
    else
        D = rand(Binomial(model.Dmax - 1, model.p)) + 1
    end

    dhyper = sample_rate_hyper(V_KM, model.c)   # d | V, conjugate

    state = Dict("U_NK" => U_NK, "V_KM" => V_KM, "d" => dhyper, "D"=>D)
    return state
end

function forward_sample(model::OrderStatisticPoissonMF; state=nothing, info=nothing)
    if isnothing(state)
        state = sample_prior(model)
    end
    Mu_NM = state["U_NK"] * state["V_KM"]
    D = state["D"]
    if model.type == 1
        j = 1
    elseif model.type == 2
        j = div(D,2) + 1
    else
        j = D
    end
    Y_NM = rand.(OrderStatistic.(Poisson.(Mu_NM), D, j))
    #Z_NMK = zeros(Int, model.N, model.M, model.K)
    # for n in 1:model.N
    #     for m in 1:model.M
    #         for k in 1:model.K
    #             Z_NMK[n,m,k] = rand(Poisson(state["U_NK"][n,k]*state["V_KM"][k,m]))
    #         end
    #     end
    # end
    data = Dict("Y_NM" => Y_NM)
    return data, state 
end

function backward_sample(model::OrderStatisticPoissonMF, data, state, mask=nothing;skipupdate=nothing)
    #some housekeeping
    Y_NM = copy(data["Y_NM"])
    U_NK = copy(state["U_NK"])
    V_KM = copy(state["V_KM"])
    dhyper = state["d"]
    D = copy(state["D"])
    if model.type == 1
        j = 1
    elseif model.type == 2
        j = div(D,2) + 1
    else
        j = D
    end
    nt = Threads.nthreads()
    Z_NK_thr = [zeros(Int, model.N, model.K) for _ in 1:nt]
    Z_MK_thr = [zeros(Int, model.M, model.K) for _ in 1:nt]
    P_K_thr = [zeros(Float64, model.K) for _ in 1:nt]
    zk_thr = [zeros(Int, model.K) for _ in 1:nt]
    #Loop over the non-zeros in Y_DV and allocate
    @views @threads for idx in 1:(model.N * model.M)
        tid = Threads.threadid()
        n = div(idx - 1, model.M) + 1
        m = mod(idx - 1, model.M) + 1
        P_K = P_K_thr[tid]
        @inbounds for k in 1:model.K
            P_K[k] = U_NK[n, k] * V_KM[k, m]
        end
        if !isnothing(mask)
            if mask[n,m] == 1
                Y_NM[n,m] = rand(OrderStatistic(Poisson(sum(P_K)), D, j))
            end
        end
        z = sampleSumGivenOrderStatistic(Y_NM[n, m], D, j, Poisson(sum(P_K)))
        if z > 0
            z_k = thin_multinomial!(zk_thr[tid], z, P_K, model.K)
            @inbounds for k in 1:model.K
                Z_NK_thr[tid][n, k] += z_k[k]
                Z_MK_thr[tid][m, k] += z_k[k]
            end
        end
    end
    Z_NK  = sum(Z_NK_thr)  
    Z_MK  = sum(Z_MK_thr)  

    A_K = fill(model.a, model.N)
    @views for k in 1:model.K
        U_NK[:, k] = rand(Dirichlet(A_K .+ Z_NK[:,k]))
    end
    
    @views for m in 1:model.M
        @views for k in 1:model.K
            post_shape = model.c + Z_MK[m,k]
            post_rate = dhyper + D
            V_KM[k, m] = rand(Gamma(post_shape, 1/post_rate))[1]
        end
    end

    if isnothing(skipupdate) || !("D" in skipupdate)
        Mu_NM = U_NK * V_KM
        D = update_D_fused(model, Y_NM, Mu_NM)
    end

    dhyper = sample_rate_hyper(V_KM, model.c)   # d | V, conjugate

    state = Dict("U_NK" => U_NK, "V_KM" => V_KM, "d" => dhyper, "D"=>D)
    return data, state
end