# Section 7.1 results: information gain, MCMC diagnostics, computing performance.
#   julia --project=. summary/flights/summarize_flights.jl

using JLD, Statistics, Printf, LogExpFunctions, CSV, DataFrames, Distributions, Random
using MCMCDiagnosticTools

const ROOT = abspath(joinpath(@__DIR__, "..", ".."))
const DIR  = get(ENV, "FLIGHTSDIR", joinpath(ROOT, "output/flights/revisionsamples"))

const MASKS  = [101, 102, 103, 104, 105]
const CHAINS = [1, 2, 3, 4]
# (D, type, g, label, baseline-key). Each family is scored against its OWN D=1 baseline so
# the hierarchical and flat comparisons are each internally consistent.
const CONFIGS = [
    (0, 1, 0, "MedPois hier, D inferred", :hier),
    (3, 1, 0, "MedPois hier, D = 3",      :hier),
    (5, 1, 0, "MedPois hier, D = 5",      :hier),
    (7, 1, 0, "MedPois hier, D = 7",      :hier),
    (9, 1, 0, "MedPois hier, D = 9",      :hier),
    (0, 2, 2, "STAR hier (sqrt)",         :hier),
    (9, 5, 0, "MedNB, D = 9 fixed",       :hier),
]
const BASELINES = Dict(:hier => (1, 1, 0))

fname(D, t, g, m, c) = t == 1 ? "MedPoissonD$(D)mask$(m)chain$(c).jld" :
                       t == 2 ? "STARg$(g)mask$(m)chain$(c).jld" :
                       t == 3 ? "MedPoissonFlatD$(D)mask$(m)chain$(c).jld" :
                       t == 5 ? "MedNBD$(D)mask$(m)chain$(c).jld" :
                                "STARFlatg$(g)mask$(m)chain$(c).jld"
loadrun(D, t, g, m, c) = load(joinpath(DIR, fname(D, t, g, m, c)))

function inforate_pooled(D, t, g, mask)
    percell = [loadrun(D, t, g, mask, c)["heldout_logmeanexp_cells"] for c in CHAINS]
    H = length(percell[1])
    pooled = [logsumexp([percell[ci][h] for ci in eachindex(CHAINS)]) - log(length(CHAINS))
              for h in 1:H]
    return mean(pooled)
end

# (draws, chains) matrix of the per-draw held-out log predictive density
function loglik_matrix(D, t, g, mask)
    cols = [loadrun(D, t, g, mask, c)["heldout_loglik_draws"] for c in CHAINS]
    return reduce(hcat, cols)
end

function mu_array(D, t, g, mask)
    per = [begin
               S = loadrun(D, t, g, mask, c)["samples"]
               cols = t == 5 ? [s["r_R"] .* (1 .- s["p_R"]) ./ s["p_R"] for s in S] :
                               [s["U_R"] for s in S]
               reduce(hcat, cols)'
           end for c in CHAINS]
    S, R = size(per[1])
    A = Array{Float64}(undef, S, length(CHAINS), R)
    for (ci, M) in enumerate(per); A[:, ci, :] = M; end
    return A
end

safe(f, x) = try f(x) catch; NaN end
ess_bulk(x) = safe(y -> ess(y; kind = :bulk), x)
ess_tail(x) = safe(y -> ess(y; kind = :tail), x)

function summarize()
    println("="^100)
    @printf("Section 7.1 -- %d splits x %d chains, %d retained draws per chain\n",
            length(MASKS), length(CHAINS), length(loadrun(0,1,0,MASKS[1],1)["heldout_loglik_draws"]))
    meta = loadrun(0, 1, 0, MASKS[1], 1)
    @printf("Hardware: %s, %d cores, %d thread(s) per run, node %s; Julia %s; commit %s\n",
            meta["cpu"], meta["ncores"], meta["nthreads"], meta["hostname"], meta["julia"], meta["gitcommit"])
    println("All models timed single-threaded on the same node. Timing excludes JIT warm-up")
    println("and held-out evaluation (recorded separately).")

    # ---------------- Table 2: information gain ----------------
    println("\n" * "="^100)
    println("TABLE 2 -- information gain over the D=1 Poisson baseline (higher is better)")
    println("mean +/- 2 SE across the five train/test splits\n")
    @printf("%-28s %10s %10s %10s\n", "model", "IG", "2*SE", "info rate")
    base = Dict(k => Dict(m => inforate_pooled(v..., m) for m in MASKS) for (k, v) in BASELINES)
    results = Dict{String,Any}()
    for (D, t, g, lab, fam) in CONFIGS
        igs = [inforate_pooled(D, t, g, m) - base[fam][m] for m in MASKS]
        irs = [inforate_pooled(D, t, g, m) for m in MASKS]
        se = std(igs) / sqrt(length(igs))
        results[lab] = (ig = mean(igs), se = se)
        @printf("%-28s %10.4f %10.4f %10.4f\n", lab, mean(igs), 2 * se, mean(irs))
    end
    for (fam, key) in BASELINES
        @printf("%-28s %10.4f %10s %10.4f\n",
                "  (baseline $(fam), D = 1)", 0.0, "--", mean(values(base[fam])))
    end

    # ---------------- Table 2b: computing performance ----------------
    println("\n" * "="^100)
    println("TABLE 2b -- computing performance (referee 2(b))")
    println("ESS/Rhat on the HELD-OUT LOG PREDICTIVE DENSITY: identifiable, and the quantity")
    println("information gain is built from, so it is comparable across all models.")
    println("ESS is the total from 4 chains; cost is the 4-chain wall-clock.\n")
    @printf("%-28s %8s %9s %7s %8s %8s %7s %9s %11s\n",
            "model", "s/chain", "s/100it", "-Inf%", "ESSbulk", "ESStail", "Rhat", "ESS/s", "s/1000ESS")
    allcfg = vcat(CONFIGS, [(1, 1, 0, "MedPois hier, D = 1", :hier)])
    for (D, t, g, lab, _) in allcfg
        times = [loadrun(D, t, g, m, c)["time"] for m in MASKS for c in CHAINS]
        tmed = median(times)
        nsweeps = loadrun(D, t, g, MASKS[1], 1)["nsweeps"]
        eb = Float64[]; et = Float64[]; rh = Float64[]; ninf = 0; ntot = 0
        for m in MASKS
            X = loglik_matrix(D, t, g, m)
            ninf += count(!isfinite, X); ntot += length(X)
            A = reshape(X, size(X, 1), size(X, 2), 1)
            push!(eb, ess_bulk(A)[1]); push!(et, ess_tail(A)[1]); push!(rh, safe(rhat, A)[1])
        end
        essb = mean(eb); cost4 = 4 * tmed     # four chains is what buys that ESS
        pinf = 100 * ninf / ntot
        if ninf > 0
            @printf("%-28s %8.1f %9.3f %6.1f%% %8s %8s %7s %9s %11s\n",
                    lab, tmed, 100 * tmed / nsweeps, pinf, "--", "--", "--", "--", "--")
        else
            @printf("%-28s %8.1f %9.3f %6.1f%% %8.0f %8.0f %7.3f %9.2f %11.1f\n",
                    lab, tmed, 100 * tmed / nsweeps, pinf, essb, mean(et), maximum(rh),
                    essb / cost4, 1000 * cost4 / essb)
        end
    end
    println("\n-Inf% = share of (draw, chain) values of the functional that are -Inf, i.e. draws")
    println("under which at least one held-out flight receives zero predictive probability.")
    println("Where that occurs, ESS/Rhat on this functional are not computable and are shown")
    println("as '--'; information gain is unaffected, since no CELL is -Inf across all draws.")

    # ---------------- decomposition + model-specific functional ----------------
    println("\n" * "="^100)
    println("DECOMPOSITION -- ESS/s separates into how well the sampler mixes per draw")
    println("and how fast draws are produced. mu_k ESS is MODEL-SPECIFIC and not")
    println("comparable across families (STAR's mu_k is on the transformed scale).\n")
    @printf("%-28s %14s %14s %16s\n", "model", "ESS/draw", "draws/s", "median ESS(mu_k)")
    for (D, t, g, lab, _) in CONFIGS
        times = [loadrun(D, t, g, m, c)["time"] for m in MASKS for c in CHAINS]
        tmed = median(times)
        ndraws = loadrun(D, t, g, MASKS[1], 1)["nsamples"]
        eb = Float64[]; emu = Float64[]; ninf = 0
        for m in MASKS
            X = loglik_matrix(D, t, g, m)
            ninf += count(!isfinite, X)
            push!(eb, ess_bulk(reshape(X, size(X, 1), size(X, 2), 1))[1])
            v = ess_bulk(mu_array(D, t, g, m))
            push!(emu, median(filter(isfinite, v)))
        end
        # same caveat as above: ESS/draw is not computable when the functional is -Inf
        essdraw = ninf > 0 ? "--" : @sprintf("%.3f", mean(eb) / (4 * ndraws))
        @printf("%-28s %14s %14.2f %16.0f\n", lab, essdraw, ndraws / tmed, mean(emu))
    end
    println("="^100)

    coverage_report()
    write_tables(results)
end

const COVERAGE_ARMS = [(0, 1, 0, "MedPois, D_k inferred"), (1, 1, 0, "Poisson, D_k = 1")]

const FLIGHTDATA = Ref{Any}(nothing)
function flightdata()
    FLIGHTDATA[] === nothing || return FLIGHTDATA[]
    df = select(CSV.read(joinpath(ROOT, "data", "flights", "flights_final.csv"), DataFrame), Not(1))
    Y = convert(Matrix{Int}, Matrix(select(df, 1)))[:, 1]
    I = convert(Matrix{Int}, Matrix(select(df, 3:4)))
    home, away = I[:, 1], I[:, 2]
    pairs = Tuple{Int,Int}[]
    for t1 in 1:99, t2 in 1:99
        any(i -> home[i] == t1 && away[i] == t2, eachindex(home)) && push!(pairs, (t1, t2))
    end
    idx = Dict(p => r for (r, p) in enumerate(pairs))
    FLIGHTDATA[] = (Y = Y, routes_N = [idx[(home[n], away[n])] for n in eachindex(home)])
end

# one posterior predictive draw for a flight on route r, under this draw's parameters
sample_pred(s, r) = (D = Int(s["D_R"][r]); mu = s["U_R"][r];
                     D == 1 ? rand(Poisson(mu)) :
                              rand(OrderStatistic(Poisson(mu), D, div(D, 2) + 1)))

function coverage_report()
    fd = flightdata()
    println("\n" * "="^100)
    println("PREDICTIVE COVERAGE -- the figures Section 7.1 quotes in prose")
    println("95% posterior predictive intervals on held-out flights, averaged over splits\n")
    @printf("%-26s %12s %14s\n", "model", "coverage", "mean width")
    for (D, t, g, lab) in COVERAGE_ARMS
        covs, wids = Float64[], Float64[]
        for m in MASKS
            S    = reduce(vcat, [loadrun(D, t, g, m, c)["samples"] for c in CHAINS])
            rows = loadrun(D, t, g, m, CHAINS[1])["heldout_rows"]
            inside, width = 0, 0.0
            iv = Dict{Int,Tuple{Float64,Float64}}()
            for n in rows
                r = fd.routes_N[n]
                lo, hi = get!(iv, r) do
                    draws = [sample_pred(s, r) for s in S]
                    (quantile(draws, 0.025), quantile(draws, 0.975))
                end
                inside += (lo <= fd.Y[n] <= hi); width += hi - lo
            end
            push!(covs, 100 * inside / length(rows)); push!(wids, width / length(rows))
        end
        @printf("%-26s %11.1f%% %13.1f\n", lab, mean(covs), mean(wids))
    end
    println("\nCoverage is over held-out flights, width in minutes; both averaged over the")
    println("five splits, which is the convention the prose states.")
end

const OUTROOT = abspath(joinpath(ROOT, "output"))
writes_draft(dir) = startswith(abspath(dir), OUTROOT)
const TABLEDIR = joinpath(ROOT, "draft", "tables")

# (D, type, g, column header) for Table 2, in the paper's column order
const T2_COLS = [(0, 1, 0, raw"$D_k$ inferred"), (3, 1, 0, raw"$D_k=3$"),
                 (5, 1, 0, raw"$D_k=5$"),       (7, 1, 0, raw"$D_k=7$"),
                 (9, 1, 0, raw"$D_k=9$"),       (9, 5, 0, raw"\edit{MedNB}"),
                 (0, 2, 2, "STAR")]

# (D, type, g, row label, blank line before?) for Table E.1, in the paper's row order
const TE1_ROWS = [(0, 1, 0, raw"MedPois, $D_k$ inferred", false),
                  (3, 1, 0, raw"MedPois, $D_k = 3$",      false),
                  (5, 1, 0, raw"MedPois, $D_k = 5$",      false),
                  (7, 1, 0, raw"MedPois, $D_k = 7$",      false),
                  (9, 1, 0, raw"MedPois, $D_k = 9$",      false),
                  (9, 5, 0, raw"MedNB, $D_k = 9$",        true),
                  (0, 2, 2, raw"STAR, $g(x) \teq \sqrt{x}$", true)]

labelof(D, t, g) = first(c[4] for c in CONFIGS if (c[1], c[2], c[3]) == (D, t, g))

function write_file(name, lines)
    if !writes_draft(DIR)
        println("-> NOT writing draft/tables/$name: input is outside output/ ($(DIR))")
        return
    end
    mkpath(TABLEDIR)
    path = joinpath(TABLEDIR, name)
    open(path, "w") do io
        for l in lines; println(io, l); end
    end
    println("-> draft/tables/$name")
end

# median over routes of a per-route diagnostic, averaged over splits, the convention
# Table E.1's caption states for ESS.
function mu_stat(D, t, g, f)
    vals = Float64[]
    for m in MASKS
        v = f(mu_array(D, t, g, m))
        push!(vals, median(filter(isfinite, v)))
    end
    return mean(vals)
end

function mu_max(D, t, g, f)
    maximum(maximum(filter(isfinite, f(mu_array(D, t, g, m)))) for m in MASKS)
end

function mu_min(D, t, g, f)
    minimum(minimum(filter(isfinite, f(mu_array(D, t, g, m)))) for m in MASKS)
end

function write_tables(results)
    # ---- Table 2: information gain ----
    best = argmax(c -> results[labelof(c[1], c[2], c[3])].ig, T2_COLS)
    cells = String[]
    for c in T2_COLS
        r = results[labelof(c[1], c[2], c[3])]
        # 2 SE, printed without a leading zero to match the column width the float is
        # tuned for; {\pm} keeps the symbol Ord so the table fits the text block.
        se = @sprintf("%.3f", 2 * r.se)[2:end]
        num = @sprintf("%.3f", r.ig)
        body = c === best ? "\\mathbf{$num}" : num
        cell = "\$$body{\\pm}$se\$"
        push!(cells, startswith(c[4], "\\edit") ? "\\edit{$cell}" : cell)
    end
    write_file("flights_inforate.tex", [
        "\\begin{tabular}{l" * "c"^length(T2_COLS) * "}",
        "\\toprule",
        "model & " * join((c[4] for c in T2_COLS), " & ") * "\\\\",
        "\\midrule",
        "\$\\Delta\\shortoverline{\\textrm{LPPD}}\$ & " * join(cells, " &\n") * " \\\\",
        "\\bottomrule",
        "\\end{tabular}"])

    # ---- Table E.1: computing performance on mu_k ----
    rows = String[]
    allrows = vcat(TE1_ROWS, [(1, 1, 0, raw"\emph{baseline}, $D_k \teq 1$", false)])
    for (i, (D, t, g, lab, gap)) in enumerate(allrows)
        gap && push!(rows, "\\addlinespace[2pt]")
        i == length(allrows) && push!(rows, "\\midrule")      # baseline sits below a rule
        tmed    = median([loadrun(D, t, g, m, c)["time"] for m in MASKS for c in CHAINS])
        nsweeps = loadrun(D, t, g, MASKS[1], 1)["nsweeps"]
        eb   = mu_stat(D, t, g, ess_bulk)
        ebn  = mu_min(D, t, g, ess_bulk)
        et   = mu_stat(D, t, g, ess_tail)
        rhm  = mu_stat(D, t, g, x -> safe(rhat, x))
        rh   = mu_max(D, t, g, x -> safe(rhat, x))
        push!(rows, @sprintf("%s & \$%.2f\$ & \$%.0f\$ & \$%.0f\$ & \$%.0f\$ & \$%.3f\$ & \$%.3f\$ & \$%.2f\$ \\\\",
                             lab, 1000 * tmed / nsweeps, eb, ebn, et, rhm, rh,
                             eb / (4 * tmed)))
    end
    write_file("flights_compute.tex", vcat([
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{6}{c}{route-level mean \$\\mu_k\$} \\\\",
        "\\cmidrule(lr){3-8}",
        "model & s/\$1{,}000\$ it & ESS\$_{\\mathrm{bulk}}\$ & ESS\$_{\\mathrm{bulk}}^{\\min}\$ & " *
        "ESS\$_{\\mathrm{tail}}\$ & \$\\widehat{R}\$ & \$\\widehat{R}_{\\max}\$ & ESS\$_{\\mathrm{bulk}}\$/s \\\\",
        "\\midrule"], rows, [
        "\\bottomrule",
        "\\end{tabular}"]))
end

summarize()
