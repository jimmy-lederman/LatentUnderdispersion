# Section 6.2 results: the parameter-recovery numbers behind Figure fig:recoverpoisson and
# the two tables (table:poisrecover, table:nbrecover) that currently sit commented out in
# draft/sections_revison2/6_2_parameter_recovery.tex.
#
#   julia --project=. analysis/synthetic/summarize_recovery.jl [poisson_dir] [negbin_dir]
#
# Reads the .jld files written by run_recovery_poisson.jl and run_recovery_negbin.jl and
# prints, per cell:
#   * the posterior mean of each parameter (what the commented-out tables report)
#   * the 95% equal-tailed credible interval (what the figure draws)
#   * the posterior mass on the TRUE D, for the Poisson models, since the draft's MinPois
#     argument is about exactly that mass sitting at D = 1 instead
#   * ESS and split-Rhat on the identified functionals
#
# Also writes draft/tables/recovery_poisson.tex and recovery_negbin.tex -- the tabular
# only; the float, caption and label live in 6_2_parameter_recovery.tex, where both tables
# are currently commented out. The figure is assembled by hand from panel PDFs and has no
# generator in this repository -- see reproduce/MANIFEST.md.

using JLD, Statistics, Printf

const ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
const PDIR = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "output", "synthetic", "recovery_poisson")
const NDIR = length(ARGS) >= 2 ? ARGS[2] : joinpath(ROOT, "output", "synthetic", "recovery_negbin")

const TYPENAME = Dict(1 => "MinPois", 2 => "MedPois", 3 => "MaxPois")
const NBNAME   = Dict(1 => "MinNB",   2 => "MedNB",   3 => "MaxNB")

ci(v) = (quantile(v, 0.025), quantile(v, 0.975))
flat(f) = vcat(load(f, "samples")...)

function poisson_section()
    rf = joinpath(PDIR, "results.jld")
    if !isfile(rf)
        println("no Poisson results in $PDIR -- run analysis/synthetic/run_recovery_poisson.jl first\n")
        return
    end
    res   = load(rf, "results")
    Dlist = load(rf, "Dlist")
    types = load(rf, "types")

    println("="^104)
    println("POISSON ORDER STATISTIC RECOVERY   (true mu = 50, N = 500, 8 chains x 500 draws after 5000 warmup)")
    println("="^104)
    @printf("%-10s %5s %18s %26s %9s %9s %8s\n",
            "model", "true D", "mean mu [95% CI]", "mean D [95% CI]", "P(D=true)", "ESS(mu)", "Rhat")
    for (d, D) in enumerate(Dlist), type in types
        f = joinpath(PDIR, "PoissonSampletype$(type)D$(D).jld")
        isfile(f) || continue
        s   = flat(f)
        mus = [x["mu"] for x in s]
        Ds  = [x["D"]  for x in s]
        mlo, mhi = ci(mus); dlo, dhi = ci(Ds)
        @printf("%-10s %6d %7.2f [%5.2f,%5.2f] %8.2f [%5.1f,%5.1f] %9.3f %9.0f %8.3f\n",
                TYPENAME[type], D, mean(mus), mlo, mhi, mean(Ds), dlo, dhi,
                mean(Ds .== D), res[d, type, 5], res[d, type, 6])
    end
    println("\nP(D=true) is posterior mass on the data-generating order. The MinPois rows are")
    println("expected to be near zero with mass piled at D = 1: D is initialized there and moves")
    println("the mean and the dispersion together, so the chain cannot climb. That is the point")
    println("the draft makes -- it is not a sampler bug.")
    println()
end

function negbin_section()
    rf = joinpath(NDIR, "results.jld")
    if !isfile(rf)
        println("no negative binomial results in $NDIR -- run analysis/synthetic/run_recovery_negbin.jl first\n")
        return
    end
    res   = load(rf, "results")
    plist = load(rf, "plist")
    types = load(rf, "types")
    D     = load(rf, "D")

    println("="^104)
    @printf("NEGATIVE BINOMIAL ORDER STATISTIC RECOVERY   (true mean = 50, D = %d fixed, N = 500, 8 chains)\n", D)
    println("="^104)
    @printf("%-8s %7s %20s %22s %11s %8s\n",
            "model", "true p", "mean alpha(1-p)/p [95% CI]", "mean p [95% CI]", "ESS(mean)", "Rhat")
    for type in types, (pi_, p) in enumerate(plist)
        f = joinpath(NDIR, "NBSampletype$(type)D$(D)p$(p).jld")
        isfile(f) || continue
        s   = flat(f)
        mns = [x["mu"] * (1 - x["p"]) / x["p"] for x in s]
        ps  = [x["p"] for x in s]
        alo, ahi = ci(mns); plo, phi = ci(ps)
        @printf("%-8s %7.2f %9.2f [%5.2f,%5.2f] %9.3f [%5.3f,%5.3f] %11.0f %8.3f\n",
                NBNAME[type], p, mean(mns), alo, ahi, mean(ps), plo, phi,
                res[type, pi_, 6], res[type, pi_, 8])
    end
    println("\nalpha(1-p)/p is the model's implied MEAN and is the quantity to compare against 50;")
    println("the sampler's \"mu\" field holds alpha, not the mean. ESS/Rhat are on this functional")
    println("and on 1/p, because alpha and p trade off against each other individually.")
    println()
end


# ---------------------------------------------------------------------------------------
# LaTeX emission. Both tables report the POSTERIOR MEAN of each parameter per cell, which
# is what the commented-out tabulars in 6_2_parameter_recovery.tex carry. The credible
# intervals printed above are what the figure draws and are deliberately not tabulated.

# A run on anything outside the repository's output/ tree -- a fixture, a scratch copy, a
# one-off grid -- must NOT touch draft/tables/. Overwriting a real table with fixture
# numbers is silent and survives into the PDF; it happened once. Legitimate overrides
# (INFOGAINDIR=infogain_eps0, a re-run under output/) stay inside output/ and still write.
const OUTROOT = abspath(joinpath(ROOT, "output"))
writes_draft(dir) = startswith(abspath(dir), OUTROOT)
const TABLEDIR = joinpath(ROOT, "draft", "tables")

function write_file(name, lines)
    if !writes_draft(PDIR)
        println("-> NOT writing draft/tables/$name: input is outside output/ ($(PDIR))")
        return
    end
    mkpath(TABLEDIR)
    open(joinpath(TABLEDIR, name), "w") do io
        for l in lines; println(io, l); end
    end
    println("-> draft/tables/$name")
end

# shared header: three model families, two statistics each
function family_header(names, stat2)
    span = join(("\\multicolumn{2}{c}{$n}" for n in names), "\n & ")
    rules = join(("\\cmidrule(lr){$(2i)-$(2i+1)}" for i in 1:length(names)), " ")
    cols  = join(("avg \$\\mu\$ & avg \$$stat2\$" for _ in names), "\n & ")
    ["\\begin{tabular}{l" * "cc"^length(names) * "}", "\\toprule",
     " & " * span * " \\\\", rules, " & " * cols * " \\\\", "\\midrule"]
end

function write_poisson_table()
    rf = joinpath(PDIR, "results.jld")
    isfile(rf) || return
    res, Dlist, types = load(rf, "results"), load(rf, "Dlist"), load(rf, "types")
    rows = String[]
    for (d, D) in enumerate(Dlist)
        cells = [@sprintf("%.2f & %.2f", res[d, t, 2], res[d, t, 3]) for t in types]
        push!(rows, @sprintf("\$D=%d\$ & %s \\\\", D, join(cells, " & ")))
    end
    write_file("recovery_poisson.tex",
               vcat(family_header(["MinPois", "MedPois", "MaxPois"], "D"),
                    rows, ["\\bottomrule", "\\end{tabular}"]))
end

function write_negbin_table()
    rf = joinpath(NDIR, "results.jld")
    isfile(rf) || return
    res, plist, types, D = load(rf, "results"), load(rf, "plist"), load(rf, "types"), load(rf, "D")
    rows = String[]
    for (pi_, p) in enumerate(plist)
        # column 4 is the implied mean alpha(1-p)/p, column 3 is p -- NOT the raw alpha in
        # column 2, which is the shape and is not what the table claims to report
        cells = [@sprintf("%.2f & %.2f", res[t, pi_, 4], res[t, pi_, 3]) for t in types]
        push!(rows, @sprintf("\$D=%d\$ \$p=%s\$ & %s \\\\", D,
                             replace(@sprintf("%.2f", p), "0." => "."), join(cells, " & ")))
    end
    write_file("recovery_negbin.tex",
               vcat(family_header(["MinNB", "MedNB", "MaxNB"], "p"),
                    rows, ["\\bottomrule", "\\end{tabular}"]))
end

poisson_section()
negbin_section()
write_poisson_table()
write_negbin_table()
