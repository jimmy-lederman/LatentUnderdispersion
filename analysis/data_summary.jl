# Every dataset statistic the paper quotes in prose, recomputed from data/.
#
#   julia --project=. analysis/data_summary.jl
#
# The tables and figures have generators; these are the numbers that appear only in running
# text -- matrix shapes, sparsity, dispersion indices -- and until now nothing recomputed
# them. Each line below prints the value and, in brackets, what the draft says, so a
# mismatch is visible without cross-referencing by hand.
#
# Dispersion index is the variance-to-mean ratio, D[Y] = Var[Y] / E[Y], as in Section 2.
#
# ORIENTATION. data/genes/cancer_small_final.csv is stored GENE-BY-SUBJECT (1000 x 309),
# while Section E describes the 309 x 1000 subject-by-gene matrix. The per-gene statistics
# below are therefore over ROWS of the file. Getting this backwards gives a per-subject
# dispersion range, which is a different and much narrower quantity.

using CSV, DataFrames, Statistics, Printf

const ROOT = abspath(joinpath(@__DIR__, ".."))
dataf(p...) = joinpath(ROOT, "data", p...)

disp(v) = (m = mean(v); m == 0 ? NaN : var(v) / m)
chk(label, got, claimed; digits = 2) =
    @printf("  %-46s %12s   [draft: %s]\n", label,
            got isa Integer ? string(got) : string(round(got, digits = digits)), claimed)

function flights()
    println("\nSection 7.1 -- flights   data/flights/flights_final.csv")
    df = select(CSV.read(dataf("flights", "flights_final.csv"), DataFrame), Not(1))
    Y = convert(Vector{Int}, Matrix(select(df, 1))[:, 1])
    I = convert(Matrix{Int}, Matrix(select(df, 3:4)))
    pairs = unique(collect(zip(I[:, 1], I[:, 2])))
    chk("flights", length(Y), "42,773")
    chk("routes", length(pairs), "583")
    chk("airports", length(unique(vcat(I[:, 1], I[:, 2]))), "99")
    # The draft said 4.56 until 3 Nov 2026, which was sqrt(20.7471) -- the square root of
    # the paper's own D[Y] = Var(Y)/E[Y] (Section 1), and so not comparable with the
    # within-route figure beside it. Corrected to 20.75 in 7_1_flights.tex.
    chk("marginal dispersion index D[Y] = Var/E", disp(Y), "20.75")
    # the average WITHIN-route dispersion, the quantity that motivates the model
    byroute = Dict{Tuple{Int,Int},Vector{Int}}()
    for n in eachindex(Y); push!(get!(byroute, (I[n,1], I[n,2]), Int[]), Y[n]); end
    # The draft said 0.64 until 3 Nov 2026, which is the FLIGHT-WEIGHTED average and not
    # the unweighted (1/583) sum the text's formula writes. Corrected to 0.71, the value
    # that formula actually produces. The weighted figure is kept below so the two are
    # never confused again.
    big = [v for v in values(byroute) if length(v) > 1]
    chk("within-route, unweighted (1/583) sum", mean(disp.(big)), "0.71")
    chk("  within-route, flight-weighted (not quoted)",
        sum(length(v) * disp(v) for v in big) / sum(length(v) for v in big), "--")
end

function covid()
    println("\nSection 7.2 -- COVID   data/covid/usafull_final.csv")
    raw = Matrix(CSV.read(dataf("covid", "usafull_final.csv"), DataFrame))
    # row 1 is the day index; column 1 is a row id, 2 the FIPS, 3 the population, 4 the
    # t = 0 count the autoregression conditions on, 5:end the T modelled days
    Y = raw[2:end, 5:end]
    chk("counties", size(Y, 1), "3,104")
    chk("days T", size(Y, 2), "295")
end

function genes()
    println("\nAppendix E -- genes   data/genes/cancer_small_final.csv   (stored gene-by-subject)")
    # EVERY column is a subject -- there is no row-name column, despite the x1, x2, ...
    # header. Dropping the first one silently reports 308 subjects and inflates sparsity.
    Y = Matrix(CSV.read(dataf("genes", "cancer_small_final.csv"), DataFrame))
    chk("genes (rows)", size(Y, 1), "1,000")
    chk("subjects (cols)", size(Y, 2), "309")
    # The draft said 40% until 3 Nov 2026; the shipped 1000 x 309 matrix is 46.0% zero.
    chk("sparsity %", 100 * mean(Y .== 0), "46")
    chk("  median per-gene zero share %", 100 * median([mean(Y[g, :] .== 0) for g in 1:size(Y, 1)]), "--")
    chk("marginal dispersion index", disp(vec(Float64.(Y))), "~130,000", digits = 0)
    pg = filter(isfinite, [disp(Float64.(Y[g, :])) for g in 1:size(Y, 1)])
    @printf("  %-46s %12s   [draft: %s]\n", "per-gene dispersion range",
            @sprintf("%.0f .. %.0f", minimum(pg), maximum(pg)), "~50 .. 600,000")
end

function birds()
    println("\nAppendix E -- birds   data/birds/")
    C = Matrix(CSV.read(dataf("birds", "birds_final_counts.csv"), DataFrame))
    X = Matrix(CSV.read(dataf("birds", "birds_final_covariates.csv"), DataFrame))
    chk("sampling sites", size(C, 1), "2,826")
    chk("species", size(C, 2) - 1, "137")
    chk("covariates Q (incl. constant)", size(X, 2) - 1, "21")
end

println("="^80)
println("Dataset statistics quoted in the text, recomputed from data/")
println("="^80)
for f in (flights, covid, genes, birds)
    try f() catch e; println("  FAILED: ", sprint(showerror, e)); end
end
println("\n" * "="^80)
println("Statistics of FITS -- information gain, ESS, Rhat, coverage -- are not here. They")
println("come from the per-study summarize_*.jl scripts; see reproduce/MANIFEST.md.")
