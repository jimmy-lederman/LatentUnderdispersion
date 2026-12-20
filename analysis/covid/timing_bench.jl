# Section 7.2 / Appendix E: PINNED-HARDWARE per-sweep cost for each arm of the COVID grid.
#
#   julia -t 8 --project=. analysis/covid/timing_bench.jl [warm] [timed] [rounds]
#
# WHY THIS EXISTS. The s/1k and ESS/s columns of Table E.4 were taken from the `seconds`
# field of the information-gain grid's own cells. That grid was deliberately NOT pinned to a
# hardware class (cluster/covid/configs.sh: "this one is diagnostics, so pinning would only
# lengthen the queue ... must NOT be used for the paper's compute table") and it ran at %23
# concurrency on shared nodes, where submit_infogain_eps0.sbatch measured p25 4.60 / median
# 5.54 / p75 6.06 s/sweep from packing ALONE. The between-arm spread it reported (4162-4834
# s/1k) sits inside that noise band, and the column came out NON-MONOTONE in D -- the D = 9
# arm reading 6.6% FASTER than the D = 1 Poisson baseline. That cannot be right: the
# latent-sum sampler takes D sequential steps per cell, so cost rises with D. The repo's own
# measurements say so three times over --
#
#   * tests/covid/FINDINGS.md, 200-county ablation: D = 1 fixed 0.7 min, D = 9 fixed 8.6 min,
#     D inferred 12.0 min, with the note "cost grows roughly linearly in D".
#   * tests/covid/FINDINGS.md: wiring skipupdate=["D_NM"] made the D = 1 baseline 5.7x
#     cheaper, because the discarded D / Polya-gamma branch was 83% of the sweep.
#   * analysis/covid/runcovid.jl's own ANNEAL comment: "a D = 1 sweep costs ~1.1 s against
#     ~4.5 s at D ~ 8".
#
# summarize_covid.jl still carries the comment that made this script necessary: "NO TIMING
# COLUMN ... the paper's compute figures must come from a dedicated pinned-hardware benchmark
# instead." This is that benchmark.
#
# WHAT IT MEASURES. The MCMC sweep and nothing else: no held-out evaluation, no per-draw
# storage, no full-surface accumulators, no checkpoint writes. That matches the convention of
# the flights compute table (analysis/flights/runflights.jl stores `time` for the `fit` call
# only, "JIT warm-up and the evaluation below are excluded"), so Tables D.1 and E.4 report
# the same quantity. JIT is excluded by the warm-up.
#
# HOW IT DEFENDS AGAINST THE NOISE THAT BROKE THE OLD COLUMN.
#   * ONE process, ONE machine, all arms back to back. Nothing is compared across nodes.
#   * Threads fixed and identical for every arm; BLAS pinned to 1 (the model does this too,
#     but only once it loads, and OpenBLAS sizes its pool from the physical core count).
#   * Arms are timed ROUND-ROBIN over `rounds` passes rather than one arm at a time, so
#     thermal throttling or a background process hits every arm equally instead of
#     penalising whichever arm happened to run during it.
#   * Per-sweep times are kept individually. The reported figure is the MEDIAN over all
#     timed sweeps of an arm, and the IQR is printed, so a transient stall cannot move the
#     headline number the way a mean would.
#
# THE STATE IT TIMES. Cost depends on the state: the latent-sum draw is O(D) per cell and
# its Poisson means run into the hundreds of thousands in the large-count counties, which is
# where FINDINGS.md says the cost concentrates. Timing a prior draw therefore UNDERSTATES
# the converged cost -- which is exactly how tests/covid/arm_cost.jl (3 warm sweeps from the
# prior) came to report a flat 1.48-1.76 s across D = 1..9 and seemed to corroborate the bad
# column. So every arm is warmed for `warm` sweeps at the campaign's exact configuration and
# initialisation before any timing starts, and the mean D in the timing window is reported
# alongside each figure so the reader can check the inferred arm actually reached its plateau
# (the grid's converged mean D is ~7.8; FINDINGS.md says the climb takes 4000-5000 sweeps).
#
# The configuration below RESTATES runcovid.jl's defaults -- the paper's grid -- rather than
# overriding them. If one ever disagrees with runcovid.jl, runcovid.jl is the authority.

ROOTDIR = abspath(joinpath(@__DIR__, "../.."))
include(joinpath(ROOTDIR, "models/covid/covid.jl"))
using CSV, DataFrames, Random, Printf, Statistics, LinearAlgebra, JLD

BLAS.set_num_threads(1)

warm   = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 500
timed  = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20
rounds = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 3
outdir = get(ENV, "TIMINGDIR", joinpath(ROOTDIR, "output/covid/timing"))
mkpath(outdir)

# The grid's six arms. 0 = D inferred; n > 0 = D pinned at n, which also skips the whole
# D / Polya-gamma / beta / tau block (skipupdate), exactly as runcovid.jl does.
ARMS = [parse(Int, s) for s in split(get(ENV, "ARMS", "1,3,5,7,9,0"), ",")]
armlabel(d) = d == 0 ? "D_{i,t} inferred" : d == 1 ? "Poisson (D_{i,t} = 1)" : "D_{i,t} = $d"

println("Julia ", VERSION, "  threads = ", Threads.nthreads(),
        "  BLAS = ", BLAS.get_num_threads(), "  host = ", gethostname(),
        "  cpu = ", Sys.CPU_NAME)
println("warm = $warm   timed = $timed   rounds = $rounds   arms = ", join(ARMS, ","))
flush(stdout)

# ---- data and mask: identical to runcovid.jl -------------------------------------------
cumdf = Matrix(CSV.read(joinpath(ROOTDIR, "data/covid/usafull_final.csv"), DataFrame))[2:end, 4:end]
Y0_N = Int.(reshape(cumdf[:,1], :, 1))
Y_NM = cumdf[:, 2:end]
data = Dict("Y_NM" => Y_NM); N, M = size(Y_NM); info = Dict("Y0_N" => Y0_N)

const MASKSEED = parse(Int, get(ENV, "MASKSEED", "101"))
Random.seed!(MASKSEED)
mc = rand(N) .< 0.2
mask_NM = falses(N, M)
for t in (M-9):M; mask_NM[:, t] = mc; end

inc = Matrix{Float64}(undef, N, M)
for i in 1:N
    inc[i,1] = max(Y_NM[i,1] - Y0_N[i], 0)
    for t in 2:M; inc[i,t] = max(Y_NM[i,t] - Y_NM[i,t-1], 0); end
end
mean_inc = mean(inc)

# ---- model: the campaign's configuration (runcovid.jl defaults) -------------------------
const EPS_FIXED = parse(Float64, get(ENV, "EPS", "0"))
K    = parse(Int, get(ENV, "KFAC", "5"))
Q    = parse(Int, get(ENV, "QDIM", "1"))
Dmax = 9
ATHETA = parse(Float64, get(ENV, "ATHETA", "1.0"))
cphi   = parse(Float64, get(ENV, "CPHI", "100"))
PHI_GROUP[] = false

model = covid4(N, M, K, Q, Dmax, ATHETA, 1.0, cphi, 0.1, 0.5, 1.0,
               0.01, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
               false,   # hier_b
               true,    # scale_move
               false,   # eps_mh
               true,    # use_offset
               false,   # shear_move
               true,    # collapsed: theta by the collapsed slice step
               false,   # iid_phi
               true,    # phi_da: HYBRID -- phi keeps the CRT / forward pass
               false)   # dir_theta
println("N = $N, M = $M, K = $K, Q = $Q, Dmax = $Dmax, eps = $EPS_FIXED, c = $cphi")
println("sampler: hybrid (theta collapsed, phi PGDS)")
flush(stdout)

# ---- one arm's state, initialised exactly as runcovid.jl initialises a chain -------------
const CHAINSEED = parse(Int, get(ENV, "CHAINSEED", "1"))

function initstate(dfix)
    Random.seed!(CHAINSEED)
    st = sample_prior(model, info)
    st["eps"] = EPS_FIXED
    dfix > 0 && (st["D_NM"] = fill(dfix, N, M))
    # phi's prior draw is SCALE-CORRECTED, as in runcovid.jl: Gamma(0.01, 1) starts the
    # growth term ~0.01 while the data needs ~14, and the augmentation allocates counts in
    # proportion to current values, so a start near zero never grows -- and a chain whose
    # factors never grow is also a chain whose latent sums, and so whose COST, are wrong.
    target = max(mean_inc - st["eps"], 1e-6)
    st["V_KM"] = st["V_KM"] .* (target / max(mean(st["U_NK"] * st["V_KM"]), 1e-12))
    return st
end

# one sweep of the arm, returning the new state. Mirrors the body of runcovid.jl's loop
# with every piece of instrumentation removed.
function sweep!(st, dfix)
    (_d, st2) = dfix > 0 ? backward_sample(model, data, st, mask_NM; skipupdate=["D_NM"]) :
                           backward_sample(model, data, st, mask_NM)
    st2["eps"] = EPS_FIXED
    dfix > 0 && (st2["D_NM"] = fill(dfix, N, M))
    return st2
end

# ---- warm-up ----------------------------------------------------------------------------
states = Dict{Int,Any}()
for d in ARMS
    st = initstate(d)
    t0 = time()
    for s in 1:warm
        st = sweep!(st, d)
        # meanD every 100 sweeps for the inferred arm: the reader needs to see that the
        # climb has plateaued before the timing window opens, not take it on trust.
        if d == 0 && s % 100 == 0
            @printf("  warm %-22s %5d/%d  %6.1f min  meanD %.2f\n",
                    armlabel(d), s, warm, (time()-t0)/60, mean(st["D_NM"])); flush(stdout)
        end
    end
    states[d] = st
    @printf("warmed %-24s %d sweeps in %.1f min  (%.2f s/sweep)  meanD %.2f\n",
            armlabel(d), warm, (time()-t0)/60, (time()-t0)/max(warm,1),
            mean(st["D_NM"])); flush(stdout)
end

# ---- timing: round-robin over the arms ---------------------------------------------------
persweep = Dict(d => Float64[] for d in ARMS)
meanD    = Dict(d => Float64[] for d in ARMS)
for r in 1:rounds
    for d in ARMS
        st = states[d]
        for _ in 1:timed
            t0 = time()
            st = sweep!(st, d)
            push!(persweep[d], time() - t0)
        end
        states[d] = st
        push!(meanD[d], mean(st["D_NM"]))
    end
    @printf("round %d/%d done\n", r, rounds); flush(stdout)
end

# ---- report -------------------------------------------------------------------------------
q25(v) = quantile(v, 0.25); q75(v) = quantile(v, 0.75)
println()
println("="^96)
println("Per-sweep cost by arm -- one machine, one process, $(Threads.nthreads()) threads, BLAS 1")
println("median over $(timed*rounds) timed sweeps per arm, round-robin over $rounds rounds")
println("="^96)
@printf("%-24s %10s %10s %10s %10s %8s\n", "arm", "s/sweep", "IQR lo", "IQR hi", "s/1k it", "meanD")
println("-"^96)
rows = Any[]
for d in ARMS
    v = persweep[d]
    md = median(v)
    @printf("%-24s %10.3f %10.3f %10.3f %10.0f %8.2f\n",
            armlabel(d), md, q25(v), q75(v), 1000*md, mean(meanD[d]))
    push!(rows, (dfix = d, label = armlabel(d), s_per_sweep = md,
                 iqr_lo = q25(v), iqr_hi = q75(v), s_per_1k = 1000*md,
                 meanD = mean(meanD[d]), nsweeps_timed = length(v)))
end
println("-"^96)
base = findfirst(r -> r.dfix == 1, rows)
if base !== nothing
    b = rows[base].s_per_sweep
    println()
    println("relative to the D = 1 Poisson baseline:")
    for r in rows
        @printf("  %-24s %6.2fx\n", r.label, r.s_per_sweep / b)
    end
end

gitcommit = try readchomp(`git -C $ROOTDIR describe --always --dirty`) catch; "unknown" end
outfile = joinpath(outdir, "arm_timing.jld")
save(outfile,
     "arms", [r.dfix for r in rows],
     "labels", [r.label for r in rows],
     "s_per_sweep", [r.s_per_sweep for r in rows],
     "s_per_1k", [r.s_per_1k for r in rows],
     "iqr_lo", [r.iqr_lo for r in rows],
     "iqr_hi", [r.iqr_hi for r in rows],
     "meanD", [r.meanD for r in rows],
     "nsweeps_timed", [r.nsweeps_timed for r in rows],
     "persweep", Dict(string(d) => persweep[d] for d in ARMS),
     "warm", warm, "timed", timed, "rounds", rounds,
     "N", N, "M", M, "K", K, "Q", Q, "Dmax", Dmax, "eps_fixed", EPS_FIXED,
     "c", cphi, "a_theta", ATHETA, "maskseed", MASKSEED, "chainseed", CHAINSEED,
     "sampler", "hybrid", "nthreads", Threads.nthreads(), "blas_threads", BLAS.get_num_threads(),
     "julia", string(VERSION), "cpu", Sys.CPU_NAME, "hostname", gethostname(),
     "gitcommit", gitcommit)
println()
println("wrote ", outfile)
