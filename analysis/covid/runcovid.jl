# Section 7.2: one chain of the COVID model on the full matrix.
#   julia -t <ncpus> --project=. analysis/covid/runcovid.jl <chainSeed> [nsweeps] [outdir]
# Defaults reproduce the reported grid; DFIX and MASKSEED select the cell.

ROOTDIR = abspath(joinpath(@__DIR__, "../.."))
include(joinpath(ROOTDIR, "models/covid/covid.jl"))
using CSV, DataFrames, Random, Printf, Statistics, LinearAlgebra, JLD, LogExpFunctions

chainSeed = parse(Int, ARGS[1])
nsweeps   = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 6000
outdir    = length(ARGS) >= 3 ? ARGS[3] :
    joinpath(ROOTDIR, "output/covid/infogain_eps0",
             "D$(get(ENV, "DFIX", "0"))_mask$(get(ENV, "MASKSEED", "101"))")
BURNIN    = parse(Int, get(ENV, "BURNIN", string(nsweeps ÷ 2)))
mkpath(outdir)

const THIN       = parse(Int, get(ENV, "THIN", "1"))
const NSEG       = 8       # segments of the run for the full-surface sufficient statistics
const CKPT_EVERY = parse(Int, get(ENV, "CKPT_EVERY", "2000"))
const NCELLS     = 300     # cells for mu
const NCTY       = 200     # counties whose theta profile is tracked
const MASKSEED   = parse(Int, get(ENV, "MASKSEED", "101"))
const HOTHIN     = parse(Int, get(ENV, "HOTHIN", "10"))
const FULLSURF   = get(ENV, "FULLSURF", "1") == "1"
println("Julia ", VERSION, "  threads = ", Threads.nthreads(),
        "  BLAS = ", BLAS.get_num_threads(), "  host = ", gethostname())
flush(stdout)

# ---- data: full matrix, t = 0 split off as the conditioning value --------------------
cumdf = Matrix(CSV.read(joinpath(ROOTDIR, "data/covid/usafull_final.csv"), DataFrame))[2:end, 4:end]
Y0_N = Int.(reshape(cumdf[:,1], :, 1))
Y_NM = cumdf[:, 2:end]
data = Dict("Y_NM" => Y_NM); N, M = size(Y_NM); info = Dict("Y0_N" => Y0_N)
K    = parse(Int, get(ENV, "KFAC", "5"))
Q    = parse(Int, get(ENV, "QDIM", "1"))
Dmax = 9
println("N = $N, M = $M, K = $K, Q = $Q, Dmax = $Dmax, nsweeps = $nsweeps"); flush(stdout)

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
THETAFULL = get(ENV, "THETAFULL", "0") == "1"
icty  = THETAFULL ? collect(1:N) : sort(randperm(N)[1:NCTY])
THETAFULL && println("theta tracked for ALL $N counties (", round(N*K*4*nsweeps/1e9, digits=2), " GB/chain)")

inc = Matrix{Float64}(undef, N, M)
for i in 1:N
    inc[i,1] = max(Y_NM[i,1] - Y0_N[i], 0)
    for t in 2:M; inc[i,t] = max(Y_NM[i,t] - Y_NM[i,t-1], 0); end
end
mean_inc = mean(inc)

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
const COLLAPSED = get(ENV, "COLLAPSED", "1")
# PHIGROUP=1: tilt + curvature group moves on each factor trajectory after the theta step
PHI_GROUP[] = get(ENV, "PHIGROUP", "0") == "1"; println("phi group moves: ", PHI_GROUP[])
# DFIX=n: pin every D_it at n (n = 1 is the Poisson baseline for the information-gain
# headline); the D / PG / tau / beta block is skipped entirely.
DFIX = parse(Int, get(ENV, "DFIX", "0")); DFIX > 0 && println("D pinned at ", DFIX)
ANNEAL = parse(Int, get(ENV, "ANNEAL", "0")); ANNEAL > 0 && println("annealing: D = 1 for the first ", ANNEAL, " sweeps")
NMFINIT = get(ENV, "NMFINIT", "0") == "1"; NMFINIT && println("init: per-chain KL-NMF of the increments")
function nmf_kl(V, K, rng, iters=300)
    n, m = size(V); W = rand(rng, n, K) .+ 0.1; H = rand(rng, K, m) .+ 0.1
    for _ in 1:iters
        WH = max.(W*H, 1e-10); H .*= (transpose(W) * (V ./ WH)) ./ max.(transpose(sum(W, dims=1)), 1e-10)
        WH = max.(W*H, 1e-10); W .*= ((V ./ WH) * transpose(H)) ./ max.(transpose(sum(H, dims=2)), 1e-10)
    end
    W, H
end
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

ckpt_ok = false
if isfile(ckptfile)
    global ck = nothing
    try
        # `global` because try is a SOFT scope: at top level an assignment inside it would
        # otherwise create a new local and leave ck/ckpt_ok untouched outside the block.
        global ck = load(ckptfile)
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
    hoc  = Vector{Vector{Float32}}(); hosw = Int[]
    fc = Vector{Matrix{Int32}}()
    nsegalloc = FULLSURF ? NSEG : 0
    S1mu = zeros(Float32, N, M, nsegalloc); S2mu = zeros(Float32, N, M, nsegalloc)
    S1d  = zeros(Float32, N, M, nsegalloc); S2d  = zeros(Float32, N, M, nsegalloc)
    segn = zeros(Int, NSEG)
    S1th = zeros(Float32, N, K, NSEG); S2th = zeros(Float32, N, K, NSEG)
end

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
        try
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

gitcommit = try readchomp(`git -C $ROOTDIR describe --always --dirty`) catch; "unknown" end
hokeep = findall(>(BURNIN), hosw)
isempty(hokeep) && @warn "no per-cell held-out draws past BURNIN=$BURNIN; information rate will be empty"
heldout_logmeanexp_cells = isempty(hokeep) ? Float64[] :
    [logsumexp(Float64[hoc[t][h] for t in hokeep]) - log(length(hokeep))
     for h in eachindex(heldout)]
inforate = isempty(heldout_logmeanexp_cells) ? NaN : mean(heldout_logmeanexp_cells)
println("held-out information rate: ", inforate)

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
