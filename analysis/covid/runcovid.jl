# Section 7.2 / Appendix E: ONE chain of the COVID model on the full matrix.
#
#   julia -t <ncpus> --project=. analysis/covid/runcovid.jl <chainSeed> [nsweeps] [outdir]
#
# THE DEFAULTS ARE THE PAPER'S CONFIGURATION. Running this with a chain seed and nothing
# else fits the model of Section 7.2 with the sampler that produced the reported grid, and
# writes the cell summarize_covid.jl expects. Every knob below is still an environment
# variable so the other two grids stay reproducible from the same code -- they are the
# OVERRIDES, not the baseline:
#
#   the paper's grid (infogain_eps0)   no overrides; vary DFIX and MASKSEED over the cells
#   the eps = 0.5 robustness grid      EPS=0.5 QDIM=25 (and 10000 sweeps)
#   the iid-phi prior arm (Table E.3)  IIDPHI=1
#
# The grid is 6 arms (DFIX = 0, 1, 3, 5, 7, 9) x 5 masks (MASKSEED = 101..105) x 4 chains.
# summarize_covid.jl holds the same list and is the authority on which cells a table reads.
#
# One chain per job: chains are independent, so this parallelises across a cluster instead
# of running 4x longer in one job, and a chain that dies costs one chain.
#
# Design notes:
#   * ONE CHAIN PER JOB. Chains are independent, so this parallelises across the cluster
#     instead of running 4x longer in one job, and a chain that dies costs one chain.
#   * CHECKPOINTS every `ckpt_every` sweeps, and resumes from the checkpoint if one exists.
#     A 6-hour job that hits the wall clock can be resubmitted and continues.
#   * Saves per-draw FUNCTIONALS, not states. A full state is ~40 MB; the functionals are
#     ~70 MB for the whole chain.
#   * OPENBLAS_NUM_THREADS=1 must be set in the job script. The model file also calls
#     BLAS.set_num_threads(1), but only once it loads, and OpenBLAS sizes its pool from the
#     machine's physical cores, not the cgroup -- a 2-CPU job on a 64-core node otherwise
#     spawns 64 BLAS threads.

ROOTDIR = abspath(joinpath(@__DIR__, "../.."))
include(joinpath(ROOTDIR, "models/covid/covid.jl"))
using CSV, DataFrames, Random, Printf, Statistics, LinearAlgebra, JLD, LogExpFunctions

chainSeed = parse(Int, ARGS[1])
nsweeps   = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 6000
# Default output is the cell of the paper's grid this run represents, so a bare invocation
# lands where summarize_covid.jl looks for it. DFIX/MASKSEED are read again below; they are
# read here too because outdir has to be known before they are parsed.
outdir    = length(ARGS) >= 3 ? ARGS[3] :
    joinpath(ROOTDIR, "output/covid/infogain_eps0",
             "D$(get(ENV, "DFIX", "0"))_mask$(get(ENV, "MASKSEED", "101"))")
BURNIN    = parse(Int, get(ENV, "BURNIN", string(nsweeps ÷ 2)))
mkpath(outdir)

# Every sweep is stored by default (author's preference, 2026-09-16); THIN=n in the
# environment keeps every n-th. Unthinned, a 15000-sweep chain file is ~250 MB (mu at 300
# cells, the 60-county loading profiles, the K x M trajectories, D at the cells, and the
# full-surface sufficient statistics), which is fine in project space.
const THIN       = parse(Int, get(ENV, "THIN", "1"))
const NSEG       = 8       # segments of the run for the full-surface sufficient statistics
# Checkpoint cadence. Each checkpoint is a full rewrite (~880 MB with THETAFULL=1), and
# writing a 29 MB HDF5 dataset to this Lustre filesystem intermittently fails with
# errno 14 'Bad address' -- measured at roughly 1 chain in 4 over a 10000-sweep run. Fewer
# writes means fewer chances to hit it; the cost is re-running up to CKPT_EVERY sweeps after
# a kill. The save is also guarded below, so a failure is no longer fatal.
const CKPT_EVERY = parse(Int, get(ENV, "CKPT_EVERY", "2000"))
const NCELLS     = 300     # cells for mu
const NCTY       = 200     # counties whose theta profile is tracked
# THETAFULL=1: track theta for EVERY county per draw rather than a subset of NCTY. This is
# the only array in the file that scales with N x K x nsweeps -- 3104 x 5 Float32 is 62 KB a
# draw, so 931 MB a chain against the subset's 60 MB. It buys ESS (not just Rhat) on all
# 15,520 loadings: S1th/S2th already give split-Rhat for all of them from their first two
# moments, but ESS needs the draws themselves. Implemented by widening `icty`, so the
# analyser needs no change -- though aligning 3104 x 5 per draw instead of 200 x 5 makes
# analyze_diag.jl's permutation search ~15x slower, which is analysis time, not run time.
# MASKSEED=n: which forecasting split to hold out. The information-gain table reports its
# SE across these splits (summarize_covid.jl uses 101..105), so the campaign needs the seed
# to be a parameter; 101 is the split the diagnostics run used, which makes diag_final_Q1
# the (D inferred, mask 101) cell of that campaign rather than a separate artefact.
const MASKSEED   = parse(Int, get(ENV, "MASKSEED", "101"))
# HOTHIN=n: store the PER-CELL held-out log densities every n-th sweep. The per-draw SUM is
# stored every sweep regardless (it is the scalar the ESS/Rhat table reports). This is a
# STORAGE cadence, not a sampling one -- the chain itself is never thinned. The per-cell
# matrix is 6208 Float32 per draw, i.e. 372 MB/chain unthinned against a 310 MB file, and
# the information rate is a posterior mean whose autocorrelation time is ~54 sweeps, so one
# record per 10 sweeps retains effectively all of the independent information.
const HOTHIN     = parse(Int, get(ENV, "HOTHIN", "10"))
# FULLSURF=0 drops the N x M sufficient statistics for mu and D (~117 MB/chain), which are
# what give split-Rhat on all 915,680 cells -- wanted for the reported diagnostics cell and
# dead weight for the other 119 cells of the grid. The N x K statistics for theta are NOT
# dropped: they are ~0.5 MB and they are what Figure 10's per-county loadings are built
# from, for every county rather than the 200 tracked per draw.
const FULLSURF   = get(ENV, "FULLSURF", "1") == "1"
# BURNIN=n: sweeps at or below n are warm-up and are EXCLUDED from any derived posterior
# summary written here. The chain itself is stored in full (THIN=1) so the window can be
# revisited, but heldout_logmeanexp_cells is a posterior mean and must not average over
# warm-up. Default nsweeps/2, which is the 7500-of-15000 window every reported table uses.

println("Julia ", VERSION, "  threads = ", Threads.nthreads(),
        "  BLAS = ", BLAS.get_num_threads(), "  host = ", gethostname())
flush(stdout)

# ---- data: full matrix, t = 0 split off as the conditioning value --------------------
cumdf = Matrix(CSV.read(joinpath(ROOTDIR, "data/covid/usafull_final.csv"), DataFrame))[2:end, 4:end]
Y0_N = Int.(reshape(cumdf[:,1], :, 1))
Y_NM = cumdf[:, 2:end]
data = Dict("Y_NM" => Y_NM); N, M = size(Y_NM); info = Dict("Y0_N" => Y0_N)
# KFAC / QDIM (env): number of factors and the dimension of the logistic factor model
# for the order prior rho_{it} = logistic(beta_i' tau_t). Paper: K = 5, Q = 1.
# Q = 1 (a per-day rho_t with a scalar county loading), NOT the 25 of the original
# submission: Q = 25 produced D-level modes and factor death in 1-2 of every 4 chains,
# while Q = 1 removed both and reproduced the submission's held-out fit in every chain.
K    = parse(Int, get(ENV, "KFAC", "5"))
Q    = parse(Int, get(ENV, "QDIM", "1"))
Dmax = 9
println("N = $N, M = $M, K = $K, Q = $Q, Dmax = $Dmax, nsweeps = $nsweeps"); flush(stdout)

# ---- held-out mask: the same forecasting mask the run script uses ---------------------
# Identical construction to analysis/covid/older_runcovid/runcovid_heldout.jl's make_forecasting_mask, so
# MASKSEED=101 reproduces that script's mask exactly.
Random.seed!(MASKSEED)
mc = rand(N) .< 0.2
mask_NM = falses(N, M)
for t in (M-9):M; mask_NM[:, t] = mc; end
heldout = findall(mask_NM)
const ENDLEN = 10                 # forecast horizon: the mask holds out the last 10 days
hocty = findall(mc)               # the counties those held-out days belong to

# fixed monitoring sets, identical across chains
Random.seed!(20260810)
cells = [(rand(1:N), rand(1:M)) for _ in 1:NCELLS]
# Default OFF: no table or figure reads the per-draw theta trace -- they are all built from
# the durable companion, which never carries it, and from S1th/S2th, which are written
# either way. The campaign set THETAFULL=1 for the loadings ESS in the mixing work, at
# 931 MB/chain against 60 MB. Switching it does not perturb the chain: the sampler is
# reseeded from chainSeed afterwards.
THETAFULL = get(ENV, "THETAFULL", "0") == "1"
icty  = THETAFULL ? collect(1:N) : sort(randperm(N)[1:NCTY])
THETAFULL && println("theta tracked for ALL $N counties (", round(N*K*4*nsweeps/1e9, digits=2), " GB/chain)")

inc = Matrix{Float64}(undef, N, M)
for i in 1:N
    inc[i,1] = max(Y_NM[i,1] - Y0_N[i], 0)
    for t in 2:M; inc[i,t] = max(Y_NM[i,t] - Y_NM[i,t-1], 0); end
end
mean_inc = mean(inc)

# eps is FIXED, not inferred: its posterior is determined by wherever it is initialised, it
# is confounded with the overall factor level, and fixing it gave the best held-out density
# of the three arms tested. Stated as a constant in the paper rather than reported as an
# inference.
#
# EPS=0 REMOVES IT ENTIRELY (author decision, 27 Oct 2026). eps_fixedD_test.jl showed the
# fixed-D ladder is not distorted by eps = 0.5 (changes of -0.010 at D=3 and +0.006 at D=5),
# so the floor buys nothing it needs to buy; it is dropped for a cleaner model statement at
# a measured cost of 0.004-0.021 nats. Env-configurable rather than edited in place so the
# eps = 0.5 grid stays reproducible from the same code.
#
# At EPS = 0 nothing holds mu off zero in a cell whose offset is 0 (a county before its
# first case) and whose factors have underflowed -- phi's gamma-Markov chain has a
# near-absorbing state at 0. That was never exercised by the 200-county subset test, so the
# guard below checks the FULL matrix and aborts early rather than after two days.
const EPS_FIXED = parse(Float64, get(ENV, "EPS", "0"))
println("eps fixed at ", EPS_FIXED, EPS_FIXED == 0 ? "  (REMOVED)" : "")

# DIRICHLET=1: theta on the county simplex, phi carries the scale, c from the scale rule
# (relative step sd 2% at phibar = mean daily increment x N / K), E[phi_1] = phibar.
DIRICHLET = get(ENV, "DIRICHLET", "0") == "1"
inc_mean = sum(max(Y_NM[i,t] - (t == 1 ? Y0_N[i] : Y_NM[i,t-1]), 0) for i in 1:N, t in 1:M) / (N * M)
phibar = inc_mean * N / K
cphi = DIRICHLET ? c_for_scale(0.02, phibar) : parse(Float64, get(ENV, "CPHI", "100"))
# ATHETA: shape of the theta prior (Dirichlet / Gamma); < 1 gives sparse county shares.
ATHETA = parse(Float64, get(ENV, "ATHETA", "1.0"))
# COLLAPSED selects the sampler. 1 = HYBRID (theta by the collapsed slice step, phi keeps
# the PGDS CRT/forward pass) and is the DEFAULT because it is what the reported grid ran:
# plain thinning under the offset has an autocorrelation time of ~mu/g and does not
# converge on this matrix. 2 = fully collapsed, 0 = thinning. Read once, here, so the six
# places that branch on it cannot disagree about the default.
const COLLAPSED = get(ENV, "COLLAPSED", "1")
# PHIGROUP=1: tilt + curvature group moves on each factor trajectory after the theta step
PHI_GROUP[] = get(ENV, "PHIGROUP", "0") == "1"; println("phi group moves: ", PHI_GROUP[])
# DFIX=n: pin every D_it at n (n = 1 is the Poisson baseline for the information-gain
# headline); the D / PG / tau / beta block is skipped entirely.
DFIX = parse(Int, get(ENV, "DFIX", "0")); DFIX > 0 && println("D pinned at ", DFIX)
# ANNEAL=n: hold D at 1 for the first n sweeps of the warm-up, then infer it. The D = 1
# likelihood is flat enough that the factor posterior is not ridged, so chains settle into
# the same basin before the order sharpens; D barely affects the estimate of mu, and a
# D = 1 sweep costs ~1.1 s against ~4.5 s at D ~ 8, so the warm-up is nearly free. The
# annealed sweeps are burn-in, so the kernel producing the reported draws is the certified
# one. The rho layer (PG, tau, beta) is frozen while D is pinned: conditioning it on
# D == 1 in every cell would drive rho to zero, which is not a useful starting point.
ANNEAL = parse(Int, get(ENV, "ANNEAL", "0")); ANNEAL > 0 && println("annealing: D = 1 for the first ", ANNEAL, " sweeps")
# NMFINIT=1: start each chain at its own KL-NMF factorisation of the increments (300
# multiplicative updates from a per-chain random start). NMF is non-convex, so the chains
# still start in different places -- this is a data-informed dispersed init, not a common
# one -- but each starts at a plausible temporal structure instead of a prior draw.
NMFINIT = get(ENV, "NMFINIT", "0") == "1"; NMFINIT && println("init: per-chain KL-NMF of the increments")
function nmf_kl(V, K, rng, iters=300)
    n, m = size(V); W = rand(rng, n, K) .+ 0.1; H = rand(rng, K, m) .+ 0.1
    for _ in 1:iters
        WH = max.(W*H, 1e-10); H .*= (transpose(W) * (V ./ WH)) ./ max.(transpose(sum(W, dims=1)), 1e-10)
        WH = max.(W*H, 1e-10); W .*= ((V ./ WH) * transpose(H)) ./ max.(transpose(sum(H, dims=2)), 1e-10)
    end
    W, H
end
# IIDPHI=1: replace the gamma-Markov chain on phi with iid phi_{k,t} ~ Gamma(start_V1,
# start_V2) -- the "regular MF" prior. This is the arm that justifies the temporal prior,
# replacing the old model I / II ablation (which also moved eps and so tested two things at
# once). logprior_phi_row/_vec branch on it, so the scale and shear moves stay valid and the
# two arms differ ONLY in the prior -- which matters, because the held-out comparison rewards
# whichever arm mixes better. Note the metric cannot see the prior's main benefit: the mask
# holds out the last 10 days for 20% of counties while the other 80% stay observed, so phi is
# identified at every t from cross-sectional information and no temporal extrapolation is
# required. Expect a small gain, and read it as "the prior costs nothing" rather than as the
# justification itself -- that rests on forecasting.
IIDPHI = get(ENV, "IIDPHI", "0") == "1"
IIDPHI && println("phi prior: IID Gamma(", 1.0, ", ", 1.0, ") -- no gamma-Markov chain")

model = covid4(N, M, K, Q, Dmax, ATHETA, 1.0, cphi, 0.1, 0.5, 1.0,
               DIRICHLET ? 1.0 : 0.01, DIRICHLET ? 1 / phibar : 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
               false,   # hier_b
               !DIRICHLET,  # scale_move: moot on the simplex
               false,   # eps_mh: off, it did not deliver
               true,    # use_offset
               false,   # shear_move
               COLLAPSED in ("1", "2") || DIRICHLET,   # theta by the collapsed slice step
               IIDPHI,  # iid_phi: iid phi instead of the gamma-Markov chain
               COLLAPSED == "1" || DIRICHLET,   # 1 = HYBRID: phi keeps the CRT/forward pass; 2 = full collapse
               DIRICHLET)
println("a_theta = ", ATHETA)
println("sampler: ", DIRICHLET ? "Dirichlet theta, hybrid, c = $(round(cphi, digits=3)), phibar = $(round(phibar))" :
                     COLLAPSED == "1" ? "hybrid (theta collapsed, phi PGDS)" :
                     COLLAPSED == "2" ? "fully collapsed" : "thinning")

ckptfile = joinpath(outdir, "ckpt_chain$(chainSeed).jld")
outfile  = joinpath(outdir, "diag_chain$(chainSeed).jld")

# ---- initialise, or resume ------------------------------------------------------------
# A checkpoint truncated by an earlier crash or kill must not take the chain down with it;
# if it will not load, start the chain over rather than failing the task.
ckpt_ok = false
if isfile(ckptfile)
    global ck = nothing
    try
        # `global` because try is a SOFT scope: at top level an assignment inside it would
        # otherwise create a new local and leave ck/ckpt_ok untouched outside the block.
        global ck = load(ckptfile)
        # A checkpoint truncated mid-write can still OPEN: HDF5 reads the file structure and
        # `load` returns only the datasets that reached disk. That is not a usable resume
        # point, and reading a missing key from it is a KeyError that kills the task, so
        # require every key the resume path below reads.
        local need = ["state", "sweep", "sw", "ll", "mu", "th", "ph", "dm",
                      "S1mu", "S2mu", "S1d", "S2d", "segn", "S1th", "S2th"]
        local absent = [k for k in need if !haskey(ck, k)]
        if isempty(absent)
            global ckpt_ok = true
        else
            @warn "checkpoint at $ckptfile is INCOMPLETE (missing $(join(absent, ", "))); starting this chain from scratch"
            flush(stderr)
        end
    catch e
        @warn "checkpoint at $ckptfile is unreadable; starting this chain from scratch" exception=e
        flush(stderr)
    end
end
if ckpt_ok
    state = ck["state"]; s0 = ck["sweep"]
    sw = ck["sw"]; ll = ck["ll"]; mu = ck["mu"]; th = ck["th"]; ph = ck["ph"]
    dm = ck["dm"]; dc = get(ck, "dc", Vector{Vector{Int8}}())
    hoc = get(ck, "hoc", Vector{Vector{Float32}}()); hosw = get(ck, "hosw", Int[])
    fc = get(ck, "fc", Vector{Matrix{Int32}}())
    S1mu = ck["S1mu"]; S2mu = ck["S2mu"]; S1d = ck["S1d"]; S2d = ck["S2d"]; segn = ck["segn"]
    S1th = ck["S1th"]; S2th = ck["S2th"]
    println("resuming from checkpoint at sweep $s0"); flush(stdout)
else
    Random.seed!(chainSeed)
    state = sample_prior(model, info)
    state["eps"] = EPS_FIXED
    DFIX > 0 && (state["D_NM"] = fill(DFIX, N, M))
    ANNEAL > 0 && (state["D_NM"] = fill(1, N, M))
    # phi's prior draw is SCALE-CORRECTED: Gamma(0.01, 1) starts the growth term ~0.01 while
    # the data needs ~14, and the augmentation allocates counts in proportion to current
    # values, so a start near zero never grows. Only the magnitude is corrected, so chains
    # stay dispersed and Rhat keeps its meaning.
    if NMFINIT
        incmat = Float64[max(Y_NM[i,t] - (t == 1 ? Y0_N[i] : Y_NM[i,t-1]), 0) for i in 1:N, t in 1:M]
        W, H = nmf_kl(incmat, K, MersenneTwister(chainSeed))
        # multiplicative updates leave exact zeros; every parameter here is strictly positive
        state["U_NK"] = max.(W, 1e-6); state["V_KM"] = max.(H, 1e-6)
    else
        target = max(mean_inc - state["eps"], 1e-6)
        state["V_KM"] = state["V_KM"] .* (target / max(mean(state["U_NK"] * state["V_KM"]), 1e-12))
    end
    s0 = 0
    sw = Int[]; ll = Float64[]
    mu = Vector{Vector{Float32}}(); th = Vector{Matrix{Float32}}(); ph = Vector{Matrix{Float32}}()
    dm = Float64[]
    dc = Vector{Vector{Int8}}()      # D at the tracked cells: the per-cell analogue of mu for Rhat
    # PER-CELL held-out log predictive densities, every HOTHIN-th sweep. summarize_covid.jl
    # needs these (not the sum) to form the pooled information rate: logsumexp over chains
    # per cell, then averaged over cells. `hosw` records which sweep each row came from.
    hoc  = Vector{Vector{Float32}}(); hosw = Int[]
    # POSTERIOR PREDICTIVE forecast trajectories for the held-out counties, for Figure 9's
    # credible intervals. predict_x chains the 10 steps forward from the last OBSERVED day,
    # feeding each draw into the next day's offset, which is the quantity the figure shows.
    # Stored on the HOTHIN cadence: 646 counties x 10 days as Int32 is ~26 KB per record.
    fc = Vector{Matrix{Int32}}()
    # FULL-SURFACE sufficient statistics: per-cell sum and sum of squares of the growth
    # term mu = theta*phi and of D over the stored draws, in NSEG equal segments of the run.
    # Split-Rhat on every one of the N*M cells follows from these alone (the analyser forms
    # any window from whole segments and splits it into halves); the 300-cell sample above
    # keeps the rank-normalised Rhat and ESS. Float32 keeps the file at ~120 MB.
    nsegalloc = FULLSURF ? NSEG : 0
    S1mu = zeros(Float32, N, M, nsegalloc); S2mu = zeros(Float32, N, M, nsegalloc)
    S1d  = zeros(Float32, N, M, nsegalloc); S2d  = zeros(Float32, N, M, nsegalloc)
    segn = zeros(Int, NSEG)
    # ... and of the normalised loadings theta_ik / s_k for ALL counties (N x K, ~1 MB).
    # Labels are aligned across chains at analysis time by one permutation per chain
    # (labels do not switch within a Gibbs chain); the 60-county draws keep the per-draw check.
    S1th = zeros(Float32, N, K, NSEG); S2th = zeros(Float32, N, K, NSEG)
end

# POSITIVITY GUARD (matters only at EPS = 0). Scans the FULL N x M rate matrix, not the 380
# held-out cells, because the exposure is in the TRAINING likelihood: a county before its
# first case has offset 0, and if its factors underflow then mu = 0 exactly. That is harmless
# where the observed increment is also 0 (P(0) = 1), and FATAL where it is positive, which is
# the combination counted here. Aborting on the first fatal cell costs minutes; discovering
# it from a corrupt table costs the whole grid.
function positivity_report(st, Y_NM, Y0_N, N, M, epsval, label)
    U = st["U_NK"]::Matrix{Float64}; V = st["V_KM"]::Matrix{Float64}
    G = U * V
    minmu = Inf; nzero = 0; nfatal = 0
    @inbounds for i in 1:N, t in 1:M
        off = t == 1 ? Float64(Y0_N[i]) : Float64(Y_NM[i, t-1])
        mu  = off + epsval + G[i, t]
        minmu = min(minmu, mu)
        if mu <= 0
            nzero += 1
            (Float64(Y_NM[i, t]) - off) > 0 && (nfatal += 1)
        end
    end
    @printf("  [positivity %s] min mu %.3e   mu<=0 cells %d   FATAL (mu<=0 and increment>0) %d\n",
            label, minmu, nzero, nfatal)
    flush(stdout)
    return nfatal
end

nf0 = positivity_report(state, Y_NM, Y0_N, N, M, EPS_FIXED, "init")
nf0 > 0 && error("eps = $EPS_FIXED leaves $nf0 cells with a zero rate and a positive " *
                 "increment at initialisation: the training likelihood is -Inf there. " *
                 "Aborting rather than running a corrupt chain.")
nonfinite_ho = 0

t0 = time()
for s in (s0+1):nsweeps
    global state
    pin = DFIX > 0 ? DFIX : (s <= ANNEAL ? 1 : 0)
    (_d, state) = pin > 0 ? backward_sample(model, data, state, mask_NM; skipupdate=["D_NM"]) :
                            backward_sample(model, data, state, mask_NM)
    state["eps"] = EPS_FIXED
    pin > 0 && (state["D_NM"] = fill(pin, N, M))
    if s % 100 == 0
        nfs = positivity_report(state, Y_NM, Y0_N, N, M, EPS_FIXED, "sweep $s")
        nfs > 0 && error("eps = $EPS_FIXED: $nfs cells acquired a zero rate with a positive " *
                         "increment by sweep $s (factors underflowed). Aborting.")
    end
    if s % THIN == 0
        U = state["U_NK"]::Matrix{Float64}; V = state["V_KM"]::Matrix{Float64}
        # one pass over the held-out cells serves both tables: the SUM every sweep (the
        # scalar whose ESS/Rhat is reported) and, every HOTHIN-th sweep, the per-cell vector
        # the information rate is built from.
        keepcell = (s % HOTHIN == 0)
        hv = keepcell ? Vector{Float32}(undef, length(heldout)) : Float32[]
        l = 0.0
        for (hi, ci) in enumerate(heldout)
            lh = evalulateLogLikelihood(model, state, data, info, ci[1], ci[2])
            if !isfinite(lh)
                global nonfinite_ho += 1
            end
            l += lh
            keepcell && (hv[hi] = Float32(lh))
        end
        if keepcell
            push!(hoc, hv); push!(hosw, s)
            fcm = Matrix{Int32}(undef, length(hocty), ENDLEN)
            for (ci, n) in enumerate(hocty)
                fcm[ci, :] = Int32.(predict_x(model, state, info, n, M - ENDLEN,
                                              Y_NM[n, M - ENDLEN], ENDLEN))
            end
            push!(fc, fcm)
        end
        sk = vec(sum(U, dims=1))
        push!(sw, s); push!(ll, l); push!(dm, mean(state["D_NM"]))
        push!(mu, Float32[sum(U[n,:] .* V[:,m]) for (n,m) in cells])
        push!(dc, Int8[state["D_NM"][n,m] for (n,m) in cells])
        push!(th, Float32.(U[icty, :] ./ reshape(sk, 1, K)))   # loading profile
        push!(ph, Float32.(V .* reshape(sk, K, 1)))            # scaled trajectory
        seg = min(NSEG, 1 + (s - 1) * NSEG ÷ nsweeps)
        if FULLSURF
            G = U * V; Dm = state["D_NM"]
            @views begin
                S1mu[:, :, seg] .+= Float32.(G);  S2mu[:, :, seg] .+= Float32.(G .* G)
                S1d[:, :, seg]  .+= Float32.(Dm); S2d[:, :, seg]  .+= Float32.(Dm .* Dm)
            end
        end
        # theta for ALL counties, always: Figure 10 interprets the loadings geographically,
        # and `th` above only tracks NCTY of them.
        Tn = U ./ reshape(sk, 1, K)
        @views begin S1th[:, :, seg] .+= Float32.(Tn); S2th[:, :, seg] .+= Float32.(Tn .* Tn) end
        segn[seg] += 1
    end
    if s % CKPT_EVERY == 0
        # A failed checkpoint must NOT kill the chain. HDF5 writes to this filesystem fail
        # intermittently (errno 14), and losing crash-protection is a far smaller cost than
        # losing a 10-hour chain. Write to a temporary and move, so a failure or a
        # wall-clock kill mid-write cannot leave a truncated file that the next attempt
        # would try to resume from.
        try
            # ".tmp.jld", NOT ".tmp": FileIO picks the writer from the EXTENSION, so a
            # name ending .jld.tmp raises "No applicable_savers found for UNKNOWN" and
            # every checkpoint silently fails. That bug broke checkpointing completely
            # between 3da5b19 and here, which is why timed-out cells had nothing to
            # resume from.
            tmpck = ckptfile * ".tmp.jld"
            save(tmpck, "state", state, "sweep", s, "sw", sw, "ll", ll,
                 "mu", mu, "th", th, "ph", ph, "dm", dm, "dc", dc,
                 "hoc", hoc, "hosw", hosw, "fc", fc,
                 "S1mu", S1mu, "S2mu", S2mu, "S1d", S1d, "S2d", S2d, "segn", segn, "S1th", S1th, "S2th", S2th)
            mv(tmpck, ckptfile; force=true)
        catch e
            @warn "checkpoint write failed at sweep $s; continuing without it" exception=e
            flush(stderr)
        end
        @printf("  sweep %d/%d  %.1f min  (%.2f s/sweep)  meanD %.2f\n",
                s, nsweeps, (time()-t0)/60, (time()-t0)/(s-s0), dm[end]); flush(stdout)
    end
end

# --dirty matters here: this campaign is run from an rsynced working tree that is AHEAD of
# the committed state, so a bare commit hash would misdescribe the code that produced the
# output. `git describe --always --dirty` appends "-dirty" when the tree is modified.
gitcommit = try readchomp(`git -C $ROOTDIR describe --always --dirty`) catch; "unknown" end
# heldout_logmeanexp_cells: log of the per-chain posterior MEAN predictive density per
# held-out cell, which is what summarize_covid.jl pools across chains for the information
# rate. Computed here so the analyser never has to hold the whole hoc matrix.
hokeep = findall(>(BURNIN), hosw)
isempty(hokeep) && @warn "no per-cell held-out draws past BURNIN=$BURNIN; information rate will be empty"
heldout_logmeanexp_cells = isempty(hokeep) ? Float64[] :
    [logsumexp(Float64[hoc[t][h] for t in hokeep]) - log(length(hokeep))
     for h in eachindex(heldout)]
inforate = isempty(heldout_logmeanexp_cells) ? NaN : mean(heldout_logmeanexp_cells)
println("held-out information rate: ", inforate)

# ---- writing the outputs ------------------------------------------------------------
# ORDER MATTERS. The durable companion is written FIRST and independently, because it is
# what the paper's tables and figures are built from, while the full scratch file (the only
# difference being the theta trace) is disposable -- scratch purges anyway.
#
# It used to be derived by loading the scratch file back, which meant a failed scratch write
# destroyed the deliverable as collateral damage. On 28 Oct 2026 that cost four cells ~8 h
# each: HDF5 died with errno 14 ('Bad address', NOT disk-full) writing a 29.3 MB FULLSURF
# surface at offset ~456 MB of a 485 MB file, after all 6000 sweeps had completed and the
# information rate had already been computed. Four of the first eight cells to reach the save
# failed this way. The companion is only ~122 MB, well under the offset where the fault
# appears, so writing it first takes the deliverable out of the blast radius.
function save_with_retry(path, args; tries=3, label="file")
    for a in 1:tries
        try
            tmp = path * ".tmp.jld"      # .tmp.jld, never .jld.tmp: FileIO picks by EXTENSION
            save(tmp, args...)
            mv(tmp, path, force=true)
            return true
        catch e
            @warn "$label save attempt $a/$tries failed ($path)" exception=(e, catch_backtrace())
            try; rm(path * ".tmp.jld", force=true); catch; end
            a < tries && sleep(20)
        end
    end
    return false
end

durable_args = Any["sw", sw, "ll", ll, "mu", mu, "ph", ph, "dm", dm, "dc", dc,
     "hoc", hoc, "hosw", hosw, "hothin", HOTHIN,
     "fc", fc, "fc_counties", hocty, "fc_horizon", ENDLEN,
     "heldout_logmeanexp_cells", heldout_logmeanexp_cells, "inforate", inforate,
     "maskseed", MASKSEED, "dfix", DFIX, "fullsurf", FULLSURF, "burnin", BURNIN,
     "n_inforate_draws", length(hokeep),
     "S1mu", S1mu, "S2mu", S2mu, "S1d", S1d, "S2d", S2d, "segn", segn, "nseg", NSEG, "S1th", S1th, "S2th", S2th,
     "cells", cells, "icty", icty, "heldout", [(c[1], c[2]) for c in heldout],
     "chainSeed", chainSeed, "nsweeps", nsweeps, "thin", THIN,
     "N", N, "M", M, "K", K, "Q", Q, "Dmax", Dmax, "eps_fixed", EPS_FIXED,
     "sampler", DIRICHLET ? "dirichlet-hybrid" : COLLAPSED == "1" ? "hybrid" :
                COLLAPSED == "2" ? "collapsed" : "thinning",
     "crt_tol", CRT_TOL[], "a_theta", ATHETA, "c", cphi, "KFAC", K, "QDIM", Q, "DFIX", DFIX, "ANNEAL", ANNEAL, "NMFINIT", NMFINIT, "iid_phi", IIDPHI,
     "nthreads", Threads.nthreads(), "julia", string(VERSION),
     "cpu", Sys.CPU_NAME, "gitcommit", gitcommit, "hostname", gethostname(),
     "slurmjob", get(ENV, "SLURM_JOB_ID", ""), "seconds", time()-t0]

durabledir = get(ENV, "DURABLEDIR", "")
if durabledir != ""
    mkpath(durabledir)
    dfile = joinpath(durabledir, "summary_chain$(chainSeed).jld")
    if save_with_retry(dfile, durable_args; label="durable companion")
        @printf("durable companion (%.0f MB, no theta trace) -> %s\n",
                filesize(dfile)/1e6, dfile); flush(stdout)
    else
        error("durable companion could not be written after 3 attempts: $dfile. " *
              "The sampling finished (inforate = $inforate) but the deliverable is lost; " *
              "this cell must be re-run.")
    end
end

# The full file with the theta trace: nice to have, NOT worth failing the cell over.
if !save_with_retry(outfile, vcat(Any["th", th], durable_args); label="full chain file")
    @warn "full chain file could not be written; the durable companion is already safe" outfile
else
    @printf("full chain file (%.0f MB, with theta trace) -> %s\n",
            filesize(outfile)/1e6, outfile); flush(stdout)
end

rm(ckptfile, force=true)
positivity_report(state, Y_NM, Y0_N, N, M, EPS_FIXED, "final")
@printf("non-finite held-out evaluations over the whole run: %d\n", nonfinite_ho)
@printf("done: %d sweeps in %.1f min -> %s\n", nsweeps, (time()-t0)/60, outfile)
