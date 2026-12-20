# Table E.3: the gamma-Markov prior on phi_{k,t} against an iid phi prior.
#   julia --project=. summary/covid/make_prior_table.jl [markov_dir] [iid_dir]

using JLD, Statistics, Printf

const ROOT = abspath(joinpath(@__DIR__, "..", ".."))
const MARKOV = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "output/covid/infogain_eps0")
const IID    = length(ARGS) >= 2 ? ARGS[2] : joinpath(ROOT, "output/covid/infogain_iidphi")

const OUTROOT = abspath(joinpath(ROOT, "output"))
writes_draft(dir) = startswith(abspath(dir), OUTROOT)
const TABLEDIR = joinpath(ROOT, "draft", "tables")

const MASKS  = [101, 102, 103, 104, 105]
const CHAINS = [1, 2, 3, 4]
const TYPE   = 4
const BASE_D = 1      # Poisson baseline
const INF_D  = 0      # D inferred

function path(dir, D, m, c)
    cell = joinpath(dir, "D$(D)_mask$(m)")
    for nm in ("summary_chain$(c).jld", "diag_chain$(c).jld")
        f = joinpath(cell, nm); isfile(f) && return f
    end
    return joinpath(cell, "summary_chain$(c).jld")
end
have(dir, D, m, c) = isfile(path(dir, D, m, c)) && filesize(path(dir, D, m, c)) > 0

# per-chain held-out rates for one split
function perchain(dir, D, m)
    [mean(load(path(dir, D, m, c), "heldout_logmeanexp_cells")) for c in CHAINS]
end

complete(dir, D) = [m for m in MASKS if all(have(dir, D, m, c) for c in CHAINS)]

function se2(perSplit)
    length(perSplit) > 1 || return NaN
    allv = reduce(vcat, perSplit)
    ss = std([mean(v) for v in perSplit]) / sqrt(length(perSplit))
    sc = mean(std(v) for v in perSplit) / sqrt(length(allv))
    return 2 * sqrt(ss^2 + sc^2)
end

fmt(v, s, bold) = isfinite(s) ?
    @sprintf("\$%s \\pm %.3f\$", bold ? @sprintf("\\mathbf{%.3f}", v) : @sprintf("%.3f", v), s) :
    @sprintf("\$%.3f\$", v)

function main()
    for d in (MARKOV, IID)
        isdir(d) || (println("missing grid $d -- nothing to do"); return)
    end

    rate = Dict{Tuple{String,Int},Float64}()      # (grid, D) -> mean LPPD-bar
    pc   = Dict{Tuple{String,Int},Dict{Int,Vector{Float64}}}()
    for (name, dir) in (("markov", MARKOV), ("iid", IID)), D in (BASE_D, INF_D)
        ms = complete(dir, D)
        if isempty(ms)
            println("no complete runs for $name D=$D -- cannot build the table"); return
        end
        pc[(name, D)]   = Dict(m => perchain(dir, D, m) for m in ms)
        rate[(name, D)] = mean(mean(pc[(name, D)][m]) for m in ms)
    end

    # rows: gain from inferring D, within each prior
    rowgain = Dict{String,Tuple{Float64,Float64}}()
    for name in ("markov", "iid")
        ms = intersect(keys(pc[(name, INF_D)]), keys(pc[(name, BASE_D)]))
        # the baseline's chains agree closely, so each arm chain is compared against the
        # baseline's SPLIT MEAN, a chain index means nothing across arms
        per = [pc[(name, INF_D)][m] .- mean(pc[(name, BASE_D)][m]) for m in ms]
        rowgain[name] = (mean(reduce(vcat, per)), se2(per))
    end

    # margins: gain from the prior, at each D level
    colgain = Dict{Int,Tuple{Float64,Float64}}()
    for D in (BASE_D, INF_D)
        ms = intersect(keys(pc[("markov", D)]), keys(pc[("iid", D)]))
        per = [pc[("markov", D)][m] .- mean(pc[("iid", D)][m]) for m in ms]
        colgain[D] = (mean(reduce(vcat, per)), se2(per))
    end

    mg, ig = rowgain["markov"], rowgain["iid"]
    bestrow = mg[1] >= ig[1]
    cb, ci_ = colgain[BASE_D], colgain[INF_D]

    lines = [
      "\\begin{tabular}{lccc}",
      "\\toprule",
      " & \\multicolumn{2}{c}{\$\\shortoverline{\\textrm{LPPD}}\$ \$(\\uparrow)\$} & \\\\",
      "\\cmidrule(lr){2-3}",
      "\$\\phi_{k,t}\$ prior & \$D_{i,t} \\teq 1\$ & \$D_{i,t}\$ inferred",
      "  & \$\\Delta\\shortoverline{\\textrm{LPPD}}\$ from inferring \$D_{i,t}\$ \\\\",
      "\\midrule",
      @sprintf("gamma-Markov   & \$%.3f\$ & \$%.3f\$ & %s \\\\",
               rate[("markov", BASE_D)], rate[("markov", INF_D)], fmt(mg[1], mg[2], bestrow)),
      @sprintf("independent    & \$%.3f\$ & \$%.3f\$ & %s \\\\",
               rate[("iid", BASE_D)], rate[("iid", INF_D)], fmt(ig[1], ig[2], !bestrow)),
      "\\midrule",
      @sprintf("\$\\Delta\\shortoverline{\\textrm{LPPD}}\$ from the prior & %s & %s & \\\\",
               fmt(cb[1], cb[2], false), fmt(ci_[1], ci_[2], true)),
      "\\bottomrule",
      "\\end{tabular}"]

    if writes_draft(MARKOV) && writes_draft(IID)
        mkpath(TABLEDIR)
        open(joinpath(TABLEDIR, "covid_prior.tex"), "w") do io
            for l in lines; println(io, l); end
        end
        println("-> draft/tables/covid_prior.tex")
    else
        println("-> NOT writing draft/tables/covid_prior.tex: inputs are outside output/")
    end
    for l in lines; println(l); end
end

main()
