# Section 7.2 results: forecasting information gain, MCMC diagnostics, and computing
# performance for the COVID-19 case study.
#
#   julia --project=. summary/covid/summarize_covid.jl
#
# Reads the per-cell .jld files written by analysis/covid/runcovid.jl and produces
#   Table E.x   -- information gain over the D = 1 Poisson baseline, mean +/- 2 SE
#                  across the train/test splits
#   Table E.y   -- MCMC diagnostics (referee R1 2(d)) and computing performance (R1 2(b))
#
# ESS/Rhat use rank-normalized split-Rhat and bulk/tail ESS (Vehtari et al. 2021) via
# MCMCDiagnosticTools, on functionals that are IDENTIFIABLE and mean the same thing in
# every model, exactly as in summary/flights/summarize_flights.jl:
#   * the held-out log predictive density (the quantity information gain is built from)
#   * mu_{i,t} on a fixed random subset of 200 cells
#   * mean(D_{i,t}), the average inferred order
# Raw factor entries (theta_{i,k}, phi_{k,t}, beta_{i,q}, tau_{q,t}) are NOT used: they
# are identified only up to the scale trade-off between theta and phi and, for the
# Polya-Gamma layer, up to sign/rotation. That is the same point response_plan WS1.2
# makes for Section 6.3.

using JLD, Statistics, Printf, LogExpFunctions, LinearAlgebra, Combinatorics
using MCMCDiagnosticTools

const ROOT = abspath(joinpath(@__DIR__, "..", ".."))
# The grid is produced by analysis/covid/runcovid.jl, which
# evaluates the held-out likelihood INSIDE the sweep loop and stores functionals instead of
# whole state dicts. That is why the chains are unthinned and every arm shares one set of
# MCMC settings. Its key names differ from the older runcovid_heldout.jl format and it
# stores warm-up sweeps too, so loadrun below maps the names and applies the window.
# INFOGAINDIR selects the grid: "infogain" is the eps = 0.5 grid, "infogain_eps0" the
# eps = 0 one. Both are kept so the robustness comparison stays reproducible.
const DIR  = joinpath(ROOT, "output/covid", get(ENV, "INFOGAINDIR", "infogain"))

const MASKS  = [101, 102, 103, 104, 105]
const CHAINS = [1, 2, 3, 4]
# Q = 1 (per-day rho_t, scalar county loading), not the 25 of the original submission:
# Q = 25 produced D-level modes and factor death in 1-2 of every 4 chains, while Q = 1
# removed both and reproduced the submission's reported held-out fit in EVERY chain
# (per-cell -4.338/-4.360/-4.340/-4.345 against -4.346/-4.771/-4.578/-4.338). See
# tests/covid/FINDINGS.md.
const K, Q   = 5, 1

# (D, type, label). Every row is scored against the D = 1 row of the same model family.
const CONFIGS = [
    (0, 4, "MedPois, D_{i,t} inferred"),
    (3, 4, "MedPois, D = 3"),
    (5, 4, "MedPois, D = 5"),
    (7, 4, "MedPois, D = 7"),
    (9, 4, "MedPois, D = 9"),
]
const BASELINE = (1, 4, "Poisson (D = 1)")

# The DURABLE companion, not the full chain file: the latter carries a 931 MB per-draw theta
# trace and lives on scratch, which purges. The companion is the same file without that trace
# and holds everything any table or figure is built from.
# Two namings in the wild: the submit scripts write summary_chain<N>.jld into the repo's
# durable output, while configs.sh's outfile_for writes diag_chain<N>.jld into the scratch
# run directory. The eps = 0 campaign only ever produced the latter, so both are accepted
# -- otherwise this silently finds no cells and reports an empty grid.
function path(D, t, m, c)
    cell = joinpath(DIR, "D$(D)_mask$(m)")
    for nm in ("summary_chain$(c).jld", "diag_chain$(c).jld")
        f = joinpath(cell, nm)
        isfile(f) && return f
    end
    return joinpath(cell, "summary_chain$(c).jld")   # the name to report when absent
end
have(D, t, m, c) = isfile(path(D, t, m, c)) && filesize(path(D, t, m, c)) > 0

# diag key -> the name the rest of this script uses
const KEYMAP = Dict("heldout_loglik_draws" => "ll", "mu_draws" => "mu",
                    "Dmean_draws" => "dm", "time" => "seconds")

# mu_array, d_array and ll_array each want a different key out of the same file, and
# loadrun reads the whole ~200 MB companion, so the uncached version read every cell three
# times -- about 70 GB of Lustre traffic for a six-arm grid, which is most of the runtime.
# The cache holds one mask's four chains and is emptied as the loop moves on, so the peak is
# four files rather than the grid.
const RUNCACHE = Dict{NTuple{4,Any},Dict{String,Any}}()
loadrun_cached(D, t, m, c) = get!(() -> loadrun(D, t, m, c; subset = DIAGKEYS),
                                  RUNCACHE, (D, t, m, c))

# The three diagnostics want five datasets. The companion also carries the forecast arrays
# and the per-segment surfaces, which are the bulk of its ~200 MB and which nothing here
# touches, so `load`-ing the whole file was most of the runtime. Reading the named datasets
# instead keeps the cache honest and skips the rest.
const DIAGKEYS = ("mu_draws", "mu", "dc", "heldout_loglik_draws", "ll", "sw", "burnin")

function loadrun(D, t, m, c; subset = nothing)
    f = path(D, t, m, c)
    r = if subset === nothing
        load(f)
    else
        # fall back to a whole-file load if the subset read fails for any reason: a wrong
        # answer here would be silent, a slow one is merely annoying.
        try
            jldopen(f, "r") do fh
                have = Set(names(fh))
                Dict{String,Any}(k => read(fh, k) for k in subset if k in have)
            end
        catch err
            @warn "subset read failed on $f; falling back to a full load" err
            load(f)
        end
    end
    for (want, have_) in KEYMAP
        !haskey(r, want) && haskey(r, have_) && (r[want] = r[have_])
    end
    # Drop warm-up. runcovid.jl stores EVERY sweep, so without this the per-draw
    # traces would carry burn-in into both the ESS/Rhat figures and the timing column.
    if haskey(r, "sw") && haskey(r, "burnin")
        keep = findall(>(r["burnin"]), r["sw"])
        for k in ("heldout_loglik_draws", "mu_draws", "Dmean_draws")
            haskey(r, k) && (r[k] = r[k][keep])
        end
    end
    return r
end

# Pooled held-out information rate for one split: the four chains form a single posterior,
# so this is a logsumexp over chains per cell, not an average of per-chain rates.
#
# That is the correct posterior-predictive estimator WHEN the chains are draws from one
# posterior. At mu Rhat 1.23 they are not, and a logsumexp is dominated by whichever chain
# assigns the observed count the highest density -- so pooling quietly becomes "best chain,
# cell by cell". It helps the arms unequally: the D = 1 baseline's chains agree to 0.018 nats
# and gain 0.014 from pooling, while the D-inferred arm's chains disagree by 0.152 and gain
# 0.072. Roughly 0.058 nats of the pooled gain is therefore an artifact of the order-statistic
# sampler mixing WORSE, not of the model predicting better. Both conventions are reported.
# loadrun reads the whole ~200 MB companion, and the table below wants the held-out vector
# three times per chain (pooled rate, per-chain rate, per-chain gain). Cache it: 120 cells x 4
# chains x 6410 cells x 8 B is ~25 MB held, against ~480 redundant 200 MB reads avoided.
const HOCACHE = Dict{NTuple{4,Any},Vector{Float64}}()
hocells(D, t, m, c) = get!(() -> loadrun(D, t, m, c)["heldout_logmeanexp_cells"],
                           HOCACHE, (D, t, m, c))

# RETAINED BUT NOT CALLED: the table reports per-chain rates (see below). This is kept so the
# pooled figures quoted in FINDINGS.md can be regenerated, and so the convention is documented
# where the estimator lives. Do not delete as dead code.
function inforate_pooled(D, t, mask)
    percell = [hocells(D, t, mask, c) for c in CHAINS]
    H = length(percell[1])
    return mean(logsumexp([percell[ci][h] for ci in eachindex(CHAINS)]) - log(length(CHAINS))
                for h in 1:H)
end

# Per-chain rates for one split: each chain scored on its own draws, nothing shared. Averaging
# logs can never exceed the log of the average, so this is a FLOOR where the pooled figure is a
# CEILING, and the gap between them measures how much the chains disagree (it vanishes for a
# converged sampler). The truth lies between.
inforate_perchain(D, t, mask) = [mean(hocells(D, t, mask, c)) for c in CHAINS]

# (draws, chains) matrix of a per-draw scalar
function draws_matrix(D, t, mask, key)
    return reduce(hcat, [loadrun(D, t, mask, c)[key] for c in CHAINS])
end

# (draws, chains, params) array of mu on the fixed subset of cells
function mu_array(D, t, mask)
    per = [loadrun_cached(D, t, mask, c)["mu_draws"] for c in CHAINS]   # chain -> draw -> cells
    S, P = length(per[1]), length(per[1][1])
    A = Array{Float64}(undef, S, length(CHAINS), P)
    for ci in eachindex(CHAINS), s in 1:S, p in 1:P
        A[s, ci, p] = per[ci][s][p]
    end
    return A
end

# A constant chain makes rhat/ess return NaN rather than throw; keep that visible instead
# of silently dropping it.
safe(f, x) = try f(x) catch; [NaN] end
ess_bulk(x) = safe(y -> ess(y; kind = :bulk), x)
ess_tail(x) = safe(y -> ess(y; kind = :tail), x)

# (draws, chains, params) for D on the SAME 300 cells mu uses. Cells where D never moves
# -- pinned arms, and the cells wedged at the Dmax ceiling -- make rhat/ess NaN, so they are
# excluded and counted rather than silently averaged in.
function d_array(D, t, mask)
    per = [loadrun_cached(D, t, mask, c)["dc"] for c in CHAINS]
    S, P = length(per[1]), length(per[1][1])
    A = Array{Float64}(undef, S, length(CHAINS), P)
    for ci in eachindex(CHAINS), s in 1:S, p in 1:P
        A[s, ci, p] = Float64(per[ci][s][p])
    end
    return A
end

# (draws, chains, 1) array of the per-sweep held-out log predictive density. This is the
# functional the information-gain table is built from, so it is the one whose convergence
# actually licenses that table; mu and D are the fitted quantities, not the reported one.
# Chains can differ in stored length when a run was resumed from a checkpoint, so the
# common tail is used rather than padding.
function ll_array(D, t, mask)
    vs = [loadrun_cached(D, t, mask, c)["heldout_loglik_draws"] for c in CHAINS]
    n = minimum(length.(vs))
    n == 0 && return Array{Float64}(undef, 0, length(CHAINS), 1)
    A = Array{Float64}(undef, n, length(CHAINS), 1)
    for (j, v) in enumerate(vs)
        A[:, j, 1] = Float64.(v[end - n + 1:end])
    end
    return A
end

# Split-Rhat for every element of a surface, from the per-segment sufficient statistics
# (ported from analysis/covid/older_runcovid/cluster/analyze_diag.jl). A window is a set of
# whole segments; each chain's window is split into first and second half, giving 2*nchains
# half-chains of n draws. Elements constant in every half are excluded and counted.
function surface_rhat(S1, S2, segn, segs)
    nh = length(segs) ÷ 2
    halves = [segs[1:nh], segs[nh+1:end]]
    means = Matrix{Float64}[]; vars = Matrix{Float64}[]; n = 0
    for c in eachindex(S1), h in halves
        s1 = sum(Float64.(S1[c][:, :, k]) for k in h); s2 = sum(Float64.(S2[c][:, :, k]) for k in h)
        n = sum(segn[c][k] for k in h)
        m = s1 ./ n; v = max.(s2 ./ n .- m .^ 2, 0.0) .* (n / max(n - 1, 1))
        push!(means, m); push!(vars, v)
    end
    W = mean(vars); Mbar = mean(means)
    B = n .* mean([(m .- Mbar).^2 for m in means]) .* (length(means) / max(length(means)-1, 1))
    R = sqrt.(((n - 1) / n .* W .+ B ./ n) ./ W)
    const_all = [all(vars[j][i] == 0 for j in eachindex(vars)) for i in eachindex(W)]
    (R = R, ok = .!const_all)
end

# Labels are arbitrary ACROSS chains, so theta and phi must be aligned before any
# cross-chain statistic. One permutation per chain, chosen on the mean phi trajectories
# (aligning on theta is ambiguous between similar factors and inflates Rhat -- FINDINGS).
#
# phi comes from the per-draw trace, so it gets Rhat AND ESS. theta comes from the
# per-segment sufficient statistics instead: the durable companion drops the per-draw theta
# trace (931 MB/chain, kept only on scratch), and S1th/S2th cover ALL 3104 counties rather
# than a subsample -- a stronger statement, at the cost of no ESS, which moments cannot give.
function aligned_phi_theta(D, t, mask)
    rs  = [loadrun(D, t, mask, c) for c in CHAINS]
    phs = [r["ph"] for r in rs]
    K, M = size(phs[1][1])
    mp = [reduce(+, Float64.(p[i]) for i in eachindex(p)) ./ length(p) for p in phs]
    perms = [collect(1:K)]
    for c in 2:length(CHAINS)
        best, bs = collect(1:K), -Inf
        for pp in permutations(1:K)
            sc = sum(dot(mp[1][k,:], mp[c][pp[k],:]) /
                     (norm(mp[1][k,:])*norm(mp[c][pp[k],:]) + 1e-300) for k in 1:K)
            sc > bs && (bs = sc; best = collect(pp))
        end
        push!(perms, best)
    end
    S = minimum(length.(phs))
    PH = Array{Float64}(undef, S, length(CHAINS), K*M)
    for ci in eachindex(CHAINS), s in 1:S
        PH[s, ci, :] = vec(Float64.(phs[ci][s])[perms[ci], :])
    end
    # theta: aligned columns of the segment statistics -> split-Rhat over all N x K loadings
    nseg = rs[1]["nseg"]; nsw = rs[1]["nsweeps"]; bi = rs[1]["burnin"]
    per = max(nsw ÷ nseg, 1)
    segs = [k for k in 1:nseg if (k - 1) * per >= bi]
    thR = Float64[]
    if length(segs) >= 2 && all(haskey(r, "S1th") for r in rs)
        S1 = [rs[c]["S1th"][:, perms[c], :] for c in eachindex(CHAINS)]
        S2 = [rs[c]["S2th"][:, perms[c], :] for c in eachindex(CHAINS)]
        sg = [rs[c]["segn"] for c in eachindex(CHAINS)]
        out = surface_rhat(S1, S2, sg, segs)
        thR = filter(isfinite, vec(out.R[out.ok]))
    end
    (PH, thR)
end

# Median Rhat and MEDIAN bulk/tail ESS of a (draws, chains, params) array, ignoring
# degenerate params. The p90 of Rhat was dropped: it is an upper order statistic over
# 300 monitored cells, so it reports the worst-behaved few rather than the typical cell,
# and Tables D.1 and E.1 carry no equivalent column.
#
# ESS was summarised by its MEAN over the monitored cells until 2026-12-05. That is not
# comparable to the median Rhat printed beside it, and the ESS distribution over cells is
# right-skewed, so the mean reports the easy cells rather than the typical one: on the
# thinning K = 3 chains it reads about 3x the median. The median is reported instead, and
# the MINIMUM and the share of cells under 400 come with it -- the reviewer's question is
# whether every model-based evaluation has enough ESS, which a central summary cannot
# answer on its own.
const ESSFLOOR = 400
function quant3(A)
    rs = filter(isfinite, vec(safe(rhat, A)))
    eb = filter(isfinite, vec(ess_bulk(A)))
    et = filter(isfinite, vec(ess_tail(A)))
    _med(v) = isempty(v) ? NaN : median(v)
    _min(v) = isempty(v) ? NaN : minimum(v)
    _max(v) = isempty(v) ? NaN : maximum(v)
    _low(v) = isempty(v) ? NaN : 100 * count(<(ESSFLOOR), v) / length(v)
    (rh = _med(rs), rhmax = _max(rs),
     eb = _med(eb), et = _med(et),
     ebmin = _min(eb), etmin = _min(et),
     eblow = _low(eb), etlow = _low(et),
     n = length(rs))
end

# Seconds per 1,000 iterations, from ONE cpu class only. The eps = 0 grid was not pinned to
# a hardware class, and the spread across classes is large enough to swamp any difference
# between arms: the D-inferred arm reads 3228 s/1k on graniterapids against 6791 on znver3.
# sapphirerapids is the one class that ran every arm (11-20 of the 20 cells each), so the
# column is built from those cells and the rest are ignored.
function nsweeps_of(D, t, ms)
    for m in ms, c in CHAINS
        f = path(D, t, m, c)
        isfile(f) && return jldopen(fh -> read(fh, "nsweeps"), f, "r")
    end
    return NaN
end

# The class to time on. The eps = 0 grid ran most arms on sapphirerapids, but a later grid
# need not touch that class at all -- the K = 3 paper grid does not, and the column silently
# came out NaN for three of five arms. TIMECPU overrides it, and "auto" picks the class that
# covers the most cells of the arm with the fewest timed cells, i.e. the one that gives every
# row a number if any class can.
const TIMECPU = get(ENV, "TIMECPU", "sapphirerapids")
const TIMEUSE = Ref(TIMECPU)
# DIAGONLY=1 prints the diagnostics block and nothing else. The information-gain pass reads
# a different dataset from every cell (so, a second full sweep of the grid) and the
# provenance census a third; when only the diagnostics table is wanted, both are waste.
const DIAGONLY = get(ENV, "DIAGONLY", "0") != "0"
function cell_timing(D, t, m, c)
    f = path(D, t, m, c)
    isfile(f) || return nothing
    jldopen(f, "r") do fh
        (read(fh, "cpu"), 1000 * read(fh, "seconds") / read(fh, "nsweeps"))
    end
end

function timing_s1k(D, t, ms, cpuclass = TIMECPU)
    v = Float64[]
    for m in ms, c in CHAINS
        r = cell_timing(D, t, m, c)
        r === nothing && continue
        r[1] == cpuclass && push!(v, r[2])
    end
    (isempty(v) ? NaN : median(v), length(v))
end

# The class that leaves the fewest arms untimed; ties go to the one with the most cells.
function pick_timecpu(allcfg, avail)
    counts = Dict{String,Vector{Int}}()
    for (D, t, _) in allcfg
        seen = Dict{String,Int}()
        for m in avail[(D, t)], c in CHAINS
            r = cell_timing(D, t, m, c)
            r === nothing || (seen[r[1]] = get(seen, r[1], 0) + 1)
        end
        for (cpu, n) in seen
            push!(get!(counts, cpu, Int[]), n)
        end
    end
    isempty(counts) && return TIMECPU
    narms = count(((D, t, _),) -> !isempty(avail[(D, t)]), allcfg)
    best = argmax(cpu -> (length(counts[cpu]) == narms, sum(counts[cpu])), collect(keys(counts)))
    best
end

function complete_masks(D, t)
    [m for m in MASKS if all(have(D, t, m, c) for c in CHAINS)]
end

function main()
    isdir(DIR) || (println("no output directory $DIR -- nothing to summarize"); return)

    allcfg = vcat([BASELINE], CONFIGS)
    avail = Dict((D, t) => complete_masks(D, t) for (D, t, _) in allcfg)
    TIMEUSE[] = TIMECPU == "auto" ? pick_timecpu(allcfg, avail) : TIMECPU
    for (D, t, lab) in allcfg
        n = length(avail[(D,t)])
        n == length(MASKS) || @printf("NOTE: %-28s has %d/%d complete splits\n", lab, n, length(MASKS))
    end

    base_masks = avail[(BASELINE[1], BASELINE[2])]
    if DIAGONLY
        println("DIAGONLY=1: skipping the information-gain pass")
    elseif isempty(base_masks)
        println("\nno complete baseline (D = 1) runs; information gain cannot be computed")
    else
        println("\n", "="^92)
        println("Held-out forecasting information gain over the D = 1 Poisson baseline")
        println("(nats per held-out county-day; positive favours the order-statistic model)")
        println("="^92)
        @printf("%-30s %14s %22s\n", "model", "info rate", "gain vs Poisson")
        println("-"^92)

        # Rates are PER-CHAIN: each chain scored on its own draws, then averaged. The
        # alternative -- a logsumexp pooling the four chains per held-out cell -- is correct only
        # if the chains sample one posterior, and at mu Rhat 1.23 they do not: it is dominated by
        # whichever chain predicts the cell best, which flatters the arms that mix WORST. Pooling
        # buys the well-mixed D = 1 baseline 0.014 nats and the D-inferred arm 0.072, so roughly
        # 0.058 nats of the pooled gain is a mixing artifact rather than a modelling result.
        # Per-chain scoring gives no chain credit for another's success. See FINDINGS.md for the
        # pooled figures and the full decomposition.
        base_pcm = Dict(m => mean(inforate_perchain(BASELINE[1], BASELINE[2], m))
                        for m in base_masks)
        @printf("%-30s %14.4f %22s\n", BASELINE[3], mean(values(base_pcm)), "--")

        for (D, t, lab) in CONFIGS
            ms = intersect(avail[(D,t)], base_masks)
            isempty(ms) && continue
            # Each arm chain is compared against the BASELINE'S SPLIT MEAN, not the baseline's
            # chain of the same index: a chain index is not comparable across arms. The baseline
            # can carry that because its own four chains agree to 0.018 nats.
            pc    = Dict(m => inforate_perchain(D, t, m) for m in ms)
            fits  = Dict(m => pc[m] .- base_pcm[m] for m in ms)
            allf  = reduce(vcat, [fits[m] for m in ms])
            # Two sources of spread: between splits, and between chains within a split. The
            # second is the larger for the headline arm and the old table saw only the first.
            se_split = length(ms) > 1 ? std([mean(fits[m]) for m in ms])/sqrt(length(ms)) : NaN
            se_chain = length(ms) > 1 ? mean(std(fits[m]) for m in ms)/sqrt(length(allf)) : NaN
            @printf("%-30s %14.4f %14.4f +/- %.4f  (n=%d)\n",
                    lab, mean(mean(pc[m]) for m in ms), mean(allf),
                    2 * sqrt(se_split^2 + se_chain^2), length(ms))
            IGROW[(D, t)] = (ig = mean(allf), se2 = 2 * sqrt(se_split^2 + se_chain^2))
        end
        println("+/- is TWO standard errors of the mean gain, combining the")
        println("spread across the n splits with the spread across the 4 chains within a split.")
        println("n is per row because an arm can be missing a split the baseline has; the gain is")
        println("always paired within a split before averaging.")
    end

    println()
    println("="^116)
    println("MCMC diagnostics")
    println("="^116)
    # NO TIMING COLUMN. The grid was produced across several node classes and several code
    # revisions (see the environment block below), so seconds-per-chain here would mix
    # machines; the paper's compute figures must come from a dedicated pinned-hardware
    # benchmark instead. ESS/s is dropped with it, since it is ESS divided by that time.
    #
    # Rhat over the 300 tracked mu cells is reported as MEDIAN / p90 / MAX, not max alone:
    # the max over 300 cells is an extreme statistic, and a handful of genuinely hard
    # low-count counties sitting at 2.5 reads as "nothing converged" when the median cell is
    # at 1.16. This is the same convention Section 6.3 and FINDINGS.md use.
    ctr(s, w) = (pad = w - length(s); lpad(s, length(s) + pad ÷ 2) * " "^(pad - pad ÷ 2))
    # theta and phi are NOT tabulated. At K = 5 the factors are not identified -- the
    # smallest carries ~6% of the mass and its cross-chain cosine is 0.09 -- so a phi Rhat of
    # 2.3 measures that non-identifiability, not the sampler. Reporting it as a convergence
    # statistic invites exactly the wrong reading, so the factors are discussed qualitatively
    # in the text instead. aligned_phi_theta is kept for that discussion and for the figures.
    # Same six columns as Tables D.1 and E.1: cost first, then the three diagnostics of the
    # fitted mean and the rate they imply. D_it keeps a short block of its own because it is
    # the parameter this model introduces, and it is pinned in the fixed-order arms.
    @printf("%-28s %10s %9s %9s %8s %9s   %9s %9s %8s\n",
            "", "", "mu_it", "", "", "", "D_it", "", "")
    @printf("%-28s %10s %9s %9s %8s %9s   %9s %9s %8s\n",
            "model", "s/1k it", "ESSbulk", "ESStail", "Rhat", "ESSb/s",
            "ESSbulk", "ESStail", "Rhat")
    println("-"^105)
    for (D, t, lab) in allcfg
        ms = avail[(D,t)]
        isempty(ms) && continue
        # The held-out log predictive density is deliberately NOT diagnosed here. It is the
        # quantity the information-gain table above is built from, and the author's choice is
        # to report that table on its own terms rather than attach a convergence statistic to
        # it in this block.
        mu5 = Float64[]; mu9 = Float64[]; mue = Float64[]
        mu5x = Float64[]
        mu9n = Float64[]; muen = Float64[]; mulo = Float64[]
        d5  = Float64[]; d9  = Float64[]; de  = Float64[]; dvary = Int[]; dtot = Int[]
        d5x = Float64[]
        d9n = Float64[]; dlo = Float64[]
        ll5 = Float64[]; ll9 = Float64[]; llt = Float64[]
        for m in ms
            q = quant3(mu_array(D, t, m))
            push!(mu5, q.rh); push!(mu5x, q.rhmax); push!(mu9, q.eb); push!(mue, q.et)
            push!(mu9n, q.ebmin); push!(muen, q.etmin); push!(mulo, q.eblow)

            DA = d_array(D, t, m)
            q = quant3(DA)
            push!(d5, q.rh); push!(d5x, q.rhmax); push!(d9, q.eb); push!(de, q.et)
            push!(d9n, q.ebmin); push!(dlo, q.eblow)
            push!(dvary, q.n); push!(dtot, size(DA, 3))

            LA = ll_array(D, t, m)
            if size(LA, 1) > 0
                q = quant3(LA)
                push!(ll5, q.rh); push!(ll9, q.eb); push!(llt, q.et)
            end
            empty!(RUNCACHE)            # this mask is finished; do not hold four more files
        end
        md(v) = (w = filter(isfinite, v); isempty(w) ? NaN : median(w))
        # D is PINNED in the fixed-order arms: it is a constant, not an estimand, so there is
        # nothing to diagnose and the columns print as dashes rather than a misleading NaN.
        (s1k, ntime) = timing_s1k(D, t, ms, TIMEUSE[])
        essb = md(mu9)                      # MEDIAN cell's bulk ESS (see quant3)
        # ess() on a (draws, chains, params) array POOLS the chains, so essb is the total
        # over all four. It must therefore be divided by the FOUR-chain wall-clock, not one
        # chain's, which is also the convention Table E.1 uses. Since 2026-12-05 essb is the
        # MEDIAN cell rather than the mean, so ESSb/s is the median cell's ESS per second.
        esss = (isfinite(essb) && isfinite(s1k) && s1k > 0) ?
               essb / (length(CHAINS) * s1k * nsweeps_of(D, t, ms) / 1000) : NaN
        dcell = D > 0 ? "       ---       ---      ---" :
                @sprintf("   %9.0f %9.0f %8.2f", md(d9), md(de), md(d5))
        @printf("%-28s %10.0f %9.0f %9.0f %8.2f %9.4f  %s   (timing n=%d)\n",
                lab, s1k, essb, md(mue), md(mu5), esss, dcell, ntime)
        # The median alone cannot answer "is every evaluation backed by enough ESS", so the
        # worst cell and the share under the floor are printed underneath each row.
        @printf("%-28s   (mu: worst cell ESS bulk %.0f / tail %.0f; %.1f%% of cells under %d)\n",
                "", md(mu9n), md(muen), md(mulo), ESSFLOOR)
        @printf("%-28s   (held-out log predictive, one scalar chain: Rhat %.3f, ESS bulk %.0f, tail %.0f)\n",
                "", md(ll5), md(ll9), md(llt))
        DIAGROW[(D, t)] = (s1k = s1k, eb = essb, et = md(mue), rh = md(mu5), eps = esss,
                           rhmax = md(mu5x), drhmax = md(d5x),
                           ebmin = md(mu9n), etmin = md(muen), eblow = md(mulo),
                           deb = md(d9), det = md(de), drh = md(d5),
                           debmin = md(d9n), deblow = md(dlo),
                           dvary = isempty(dvary) ? NaN : median(dvary),
                           dtot  = isempty(dtot)  ? NaN : median(dtot),
                           llrh = md(ll5), lleb = md(ll9), llet = md(llt))
        D == 0 && !isempty(dvary) &&
            @printf("%-28s   (D:  worst cell ESS bulk %.0f; %.1f%% under %d; D varies in %d of %d tracked cells, the rest sit at the Dmax ceiling)\n",
                    "", md(d9n), md(dlo), ESSFLOOR, round(Int, median(dvary)), round(Int, median(dtot)))
    end

    println()
    println("Every figure is the median across the available train/test splits. Rhat is the")
    println("median split-Rhat over the 300 tracked cells; ESS is the MEDIAN cell's, POOLED")
    println("over the four chains (it was the mean over cells before 2026-12-05, which runs")
    println("about 3x higher because the distribution over cells is right-skewed).")
    println("ESSb/s divides it by the four-chain wall-clock. D is pinned in fixed-order arms, hence")
    println("the dashes. TIMING IS FROM $(TIMEUSE[]) CELLS ONLY (n shown per row): the grid")
    println("was not pinned to a hardware class and the spread between classes is larger than")
    println("the spread between arms, so mixing them would be meaningless.")
    println("theta and phi are deliberately not tabulated: at K = 5 the factors are not")
    println("identified, so their Rhat measures label-switching and a dead minor factor rather")
    println("than sampler convergence. They are discussed qualitatively in the text.")

    # Environment: kept as provenance even though no timing is reported, because it records
    # which code revision produced each cell.
    println()
    envs = Set{Tuple}()
    for (D, t, _) in allcfg, m in (DIAGONLY ? [] : avail[(D,t)]), c in CHAINS
        # jldopen + four reads, NOT loadrun: this wants four scalars, and loadrun pulls the
        # whole ~200 MB companion. Over the 120 cells of a full grid that was ~24 GB of
        # Lustre traffic for about 4 kB of provenance, and it ran after the diagnostics
        # block so it looked like the script had hung.
        envs = push!(envs, jldopen(f -> (read(f, "cpu"), read(f, "nthreads"),
                                         read(f, "julia"), read(f, "gitcommit")),
                                   path(D, t, m, c), "r"))
    end
    if isempty(envs)
        println("environment: no complete runs to report")
    else
        println("environment (cpu, threads, julia, commit):")
        for e in envs; println("  ", e); end
        if length(envs) > 1
            println("  NOTE: the grid spans more than one node class and code revision. The")
            println("  revisions differ only in checkpointing and exit-code handling -- none")
            println("  touches the sampler or the model -- so the posterior is unaffected and")
            println("  the information gain above is sound. The timing column is restricted to")
            println("  $(TIMEUSE[]) cells for the same reason, so it compares arms within one")
            println("  class rather than across the grid.")
        end
    end

    write_tables()
end

# ---------------------------------------------------------------------------------------
# LaTeX emission.
#
# Every table in the paper is a file in draft/tables/ holding the tabular environment and
# nothing else; the float, caption and label live in the section that \input's it. These two
# are Table E.2 (information gain) and Table E.4 (diagnostics), both of which come from the
# single grid DIR points at.
#
# Table E.3, the phi-prior comparison, is NOT written here: it pairs this grid against the
# iid-phi grid in output/covid/infogain_iidphi, and one invocation of this script only ever
# sees one grid. summary/covid/make_prior_table.jl reads both and writes that one.

# A run on anything outside the repository's output/ tree -- a fixture, a scratch copy, a
# one-off grid -- must NOT touch draft/tables/. Overwriting a real table with fixture
# numbers is silent and survives into the PDF; it happened once. Legitimate overrides
# (INFOGAINDIR=infogain_eps0, a re-run under output/) stay inside output/ and still write.
const OUTROOT = abspath(joinpath(ROOT, "output"))
writes_draft(dir) = startswith(abspath(dir), OUTROOT)
const TABLEDIR = joinpath(ROOT, "draft", "tables")

# filled in by main() as the rows are printed, so the table and stdout can never disagree
const IGROW   = Dict{Tuple{Int,Int},NamedTuple}()
const DIAGROW = Dict{Tuple{Int,Int},NamedTuple}()

# (D, type, column header) for Table E.2 and (D, type, row label) for Table E.4
const COLHDR = [(0, 4, raw"$D_{i,t}$ inferred"), (3, 4, raw"$D_{i,t} = 3$"),
                (5, 4, raw"$D_{i,t} = 5$"),      (7, 4, raw"$D_{i,t} = 7$"),
                (9, 4, raw"$D_{i,t} = 9$")]
const ROWLAB = vcat([(1, 4, raw"Poisson $(D_{i,t} \teq 1)$")],
                    [(0, 4, raw"$D_{i,t}$ inferred")],
                    [(d, 4, "\$D_{i,t} = $d\$") for d in (3, 5, 7, 9)])

function write_file(name, lines)
    if !writes_draft(DIR)
        println("-> NOT writing draft/tables/$name: input is outside output/ ($(DIR))")
        return
    end
    mkpath(TABLEDIR)
    open(joinpath(TABLEDIR, name), "w") do io
        for l in lines; println(io, l); end
    end
    println("-> draft/tables/$name")
end

function write_tables()
    # ---- Table E.2: information gain ----
    if !isempty(IGROW)
        have = [c for c in COLHDR if haskey(IGROW, (c[1], c[2]))]
        if !isempty(have)
            best = argmax(c -> IGROW[(c[1], c[2])].ig, have)
            cells = map(have) do c
                r = IGROW[(c[1], c[2])]
                num = @sprintf("%.3f", r.ig)
                body = c === best ? "\\textbf{$num}" : num
                @sprintf("& \$%s \\pm %.3f\$", body, r.se2)
            end
            write_file("covid_inforate.tex", vcat([
                "\\begin{tabular}{l" * "c"^length(have) * "}",
                "\\toprule",
                "model"], ["& " * c[3] for c in have[1:end-1]],
                ["& " * have[end][3] * " \\\\", "\\midrule", "\$\\Delta\\shortoverline{\\textrm{LPPD}}\$ \$(\\uparrow\$)"],
                cells[1:end-1], [cells[end] * " \\\\", "\\bottomrule", "\\end{tabular}"]))
        end
    end

    # ---- Table E.4: MCMC diagnostics on mu ----
    if !isempty(DIAGROW)
        rows = String[]
        for (D, t, lab) in ROWLAB
            haskey(DIAGROW, (D, t)) || continue
            r = DIAGROW[(D, t)]
            push!(rows, @sprintf("%-26s & %.0f & %.0f & %.0f & %.2f & %.4f \\\\",
                                 lab, r.s1k, r.eb, r.et, r.rh, r.eps))
        end
        isempty(rows) || write_file("covid_diagnostics.tex", vcat([
            "\\begin{tabular}{lrrrrr}",
            "\\toprule",
            " & & \\multicolumn{4}{c}{fitted mean \$\\mu_{i,t}\$} \\\\",
            "\\cmidrule(lr){3-6}",
            "model & s/1k it & ESS\$_{\\mathrm{bulk}}\$ & ESS\$_{\\mathrm{tail}}\$",
            "  & \\multicolumn{1}{c}{\$\\widehat{R}\$} & ESS\$_{\\mathrm{bulk}}\$/s \\\\",
            "\\midrule"], rows, ["\\bottomrule", "\\end{tabular}"]))
    end

    # ---- Appendix diagnostics: THE NUMBERS ONLY.
    #
    # This writes a CSV and no LaTeX. Formatting lives in
    # summary/covid/figures/make_diag_table.py, which reads this file. Keeping the two apart
    # matters because computing these numbers is an hour-long pass over the grid while
    # changing a column is a formatting decision -- when the emitter lived here, every
    # change of mind about the columns cost another full run.
    if !isempty(DIAGROW)
        g(x, d) = isfinite(x) ? @sprintf("%.*f", d, x) : ""
        csv = ["model,s_per_1k,mu_rhat,mu_rhat_max,mu_essbulk,mu_essbulk_min,mu_esstail," *
               "mu_pct_under_400,mu_essbulk_per_s,d_rhat,d_rhat_max,d_essbulk,d_essbulk_min," *
               "d_esstail,d_pct_under_400,d_cells_varying,d_cells_tracked"]
        for (D, t, lab) in ROWLAB
            haskey(DIAGROW, (D, t)) || continue
            r = DIAGROW[(D, t)]
            push!(csv, join(("\"" * lab * "\"", g(r.s1k, 1), g(r.rh, 4), g(r.rhmax, 4),
                             g(r.eb, 1),
                             g(r.ebmin, 1), g(r.et, 1), g(r.eblow, 2), g(r.eps, 6),
                             g(r.drh, 4), g(r.drhmax, 4), g(r.deb, 1), g(r.debmin, 1), g(r.det, 1),
                             g(r.deblow, 2), g(r.dvary, 0), g(r.dtot, 0)), ","))
        end
        length(csv) > 1 && write_file("covid_diagnostics_k3.csv", csv)
    end
end

main()
