# Is the fixed-D ladder of Table COVIDinfo measuring D, or measuring eps?
#
#   julia -t 8 --project=. revision2_experiments/covid/eps_fixedD_test.jl [ncty] [nsweeps] [nchains]
#
# THE QUESTION. Against the draft, the inferred arm's information gain rose (0.367 -> 0.557)
# while every fixed-D arm FELL, and fell monotonically in D:
#     D=3 -0.035   D=5 -0.050   D=7 -0.078   D=9 -0.117
# The grid pins eps at 0.5, where the draft inferred it (and free eps collapses to ~0.004-0.03
# on real data). Pinning it shifts mu_{i,t} half a case upward in every cell. For a DIFFUSE
# predictive distribution that is negligible -- which is why the D = 1 baseline is unaffected
# -- but a median-of-9 Poisson centred half a case too high loses real density on the ~38% of
# cells whose observed increment is zero, and a pinned D cannot adapt. The more concentrated
# the arm, the bigger the penalty: exactly the monotone pattern above. The inferred arm escapes
# it by lowering D where the offset overshoots.
#
# If that is right, part of the widened inferred-vs-fixed gap is an artefact of a constant
# chosen for the inferred model's convenience, and a referee could fairly object.
#
# THE TEST. Each arm is fitted at eps = 0.5 (what the grid did) and eps = 0 (no floor), and
# the information gain is formed WITHIN each eps against the D = 1 baseline at that same eps.
# Prediction if the hypothesis holds: the high-D gains are depressed at 0.5 and recover at 0.
# Prediction if it fails: the gains are flat in eps and the ladder is really about D.
#
# Also logged: the smallest mu reached and any non-finite held-out density, since eps = 0
# removes the positivity floor and phi's gamma-Markov chain does underflow to exactly 0.

ROOTDIR = abspath(joinpath(@__DIR__, "../.."))
include(joinpath(ROOTDIR, "models/covid/covid_final.jl"))
using CSV, DataFrames, Random, Printf, Statistics, LinearAlgebra, LogExpFunctions

ncty    = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 200
nsweeps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 3000
nchains = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 2
# ARGS[4]: comma-separated eps values to run, so the two blocks can be split across
# two jobs when one 5 h allocation cannot hold all twelve arms.
EPSV    = length(ARGS) >= 4 ? [parse(Float64, s) for s in split(ARGS[4], ",")] : [0.5, 0.0]
BURN    = nsweeps ÷ 2
println("Julia ", VERSION, "  threads = ", Threads.nthreads(), "  BLAS = ", BLAS.get_num_threads())

cumdf = Matrix(CSV.read(joinpath(ROOTDIR, "data/covid/usafull_final.csv"), DataFrame))[2:end, 4:end]
step = max(1, size(cumdf,1) ÷ ncty)
cumdf = cumdf[1:step:end, :][1:min(ncty, end), :]
Y0_N = Int.(reshape(cumdf[:,1], :, 1)); Y_NM = cumdf[:, 2:end]
data = Dict("Y_NM" => Y_NM); N, M = size(Y_NM); info = Dict("Y0_N" => Y0_N)

# the campaign's mask construction, seed 101
Random.seed!(101); mc = rand(N) .< 0.2
mask_NM = falses(N, M); for t in (M-9):M; mask_NM[:, t] = mc; end
heldout = findall(mask_NM)

inc = Matrix{Float64}(undef, N, M)
for i in 1:N
    inc[i,1] = max(Y_NM[i,1] - Y0_N[i], 0)
    for t in 2:M; inc[i,t] = max(Y_NM[i,t] - Y_NM[i,t-1], 0); end
end
mean_inc = mean(inc)
zerofrac = count(iszero, inc) / length(inc)
@printf("N = %d, M = %d, held-out = %d, mean increment = %.2f, zero-increment cells = %.1f%%\n",
        N, M, length(heldout), mean_inc, 100zerofrac)
@printf("sweeps = %d (burn-in %d), chains = %d\n\n", nsweeps, BURN, nchains)

K, Q, Dmax = 5, 1, 9
model = covid4(N, M, K, Q, Dmax, 1.0, 1.0, 100.0, 0.1, 0.5, 1.0,
               0.01, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
               false, true, false, true, false, true, false, true, false)

# returns (per-cell logmeanexp vector, min mu seen, count of non-finite held-out densities)
function fit_arm(dfix, epsval, seed)
    Random.seed!(seed)
    st = sample_prior(model, info)
    st["eps"] = epsval
    dfix > 0 && (st["D_NM"] = fill(dfix, N, M))
    target = max(mean_inc - epsval, 1e-6)
    st["V_KM"] = st["V_KM"] .* (target / max(mean(st["U_NK"] * st["V_KM"]), 1e-12))
    acc = Vector{Vector{Float64}}(); mumin = Inf; nonfin = 0
    for s in 1:nsweeps
        (_d, st) = dfix > 0 ?
            backward_sample(model, data, st, mask_NM; skipupdate=["D_NM"]) :
            backward_sample(model, data, st, mask_NM)
        st["eps"] = epsval
        dfix > 0 && (st["D_NM"] = fill(dfix, N, M))
        if s > BURN && s % 5 == 0
            v = Float64[evalulateLogLikelihood(model, st, data, info, ci[1], ci[2]) for ci in heldout]
            all(isfinite, v) ? push!(acc, v) : (nonfin += 1)
            U = st["U_NK"]; V = st["V_KM"]; G = U * V
            for m in 1:M, n in 1:N
                off = m == 1 ? Float64(Y0_N[n]) : Float64(Y_NM[n,m-1])
                mumin = min(mumin, off + st["eps"] + G[n,m])
            end
        end
    end
    H = length(heldout)
    pc = isempty(acc) ? fill(NaN, H) :
         [logsumexp([a[h] for a in acc]) - log(length(acc)) for h in 1:H]
    (pc, mumin, nonfin)
end

ARMS = [1, 3, 5, 7, 9, 0]      # 0 = inferred, last so the cheap pinned arms report first
res = Dict{Tuple{Int,Float64}, NamedTuple}()
for e in EPSV, d in ARMS
    t0 = time()
    pcs = Vector{Vector{Float64}}(); mm = Inf; nf = 0
    for c in 1:nchains
        (pc, mu, n) = fit_arm(d, e, 600 + c)
        push!(pcs, pc); mm = min(mm, mu); nf += n
    end
    H = length(heldout)
    pooled = [logsumexp([p[h] for p in pcs]) - log(length(pcs)) for h in 1:H]
    res[(d, e)] = (rate = mean(pooled), mumin = mm, nonfin = nf)
    @printf("  eps=%-4s D=%-2s  rate %8.4f   min mu %10.3e   non-finite %d   (%.1f min)\n",
            e, d == 0 ? "inf" : d, mean(pooled), mm, nf, (time()-t0)/60)
    flush(stdout)
end

println("\n", "="^78)
println("INFORMATION GAIN over the D = 1 baseline AT THE SAME eps")
@printf("%-14s %14s %14s %14s\n", "arm", "eps = 0.5", "eps = 0.0", "change")
gain(d, e) = haskey(res, (d,e)) && haskey(res, (1,e)) ?
             res[(d,e)].rate - res[(1,e)].rate : nothing
cell(x) = x === nothing ? "---" : @sprintf("%.4f", x)
for d in [3, 5, 7, 9, 0]
    g05 = gain(d, 0.5); g00 = gain(d, 0.0)
    chg = (g05 === nothing || g00 === nothing) ? "---" : @sprintf("%+.4f", g00 - g05)
    @printf("%-14s %14s %14s %14s\n", d == 0 ? "D inferred" : "D = $d", cell(g05), cell(g00), chg)
end
println()
println("If the high-D gains rise materially at eps = 0, the ladder rows in Table COVIDinfo")
println("are partly an artefact of the pinned eps and the fixed arms are handicapped. If they")
println("are flat, eps is innocent and the ladder is measuring D.")
