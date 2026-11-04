# Panel (a) of the Section 7.1 figure: posterior predictive air times on three routes.
#
#   julia --project=analysis/figures_env \
#         analysis/flights/figures/make_panel_a.jl [paneldir] [sampledir]
#
# Port of cell 6 of figures/flights/posteriorpredictives/flightposteriorpredictive.ipynb,
# the cell that wrote posterpred3revision_nolegend.pdf. The plot is the notebook's: a 1x3
# layout at 700x300, tol_light colours, each arm drawn as sticks plus a small marker
# (circle for Poisson, diamond for heterogeneous D_k), held-out flights as black verticals
# to 0.015, y limit 0.13, and the per-panel rules about which axis gets labels.
#
# Three changes, all forced:
#
#   * the notebook included models/flights_final/flights_final.jl and a separate
#     flights3base.jl for the D = 1 arm. Neither path exists any more, and both are in the
#     untracked flights_old/. The tracked models/flights/flights.jl (now the hierarchical
#     model, which carries the same likelihood) defines
#     sample_likelihood(model, mu, D, n) which already returns a Poisson draw when D = 1,
#     so ONE model serves both arms. Checked against the notebook: it drew the baseline
#     from flightsbase with D pinned to 1, which is the same distribution.
#   * samples come from output/flights/postpred/ rather than a directory beside the
#     notebook.
#   * the held-out mask is read from the .jld rather than regenerated from maskSeed, so
#     the panel cannot drift from the run if the RNG ever changes.
#
# The route pairs are the notebook's airport indices, kept as indices and resolved to codes
# at run time so a change to the airport table shows up as a title mismatch rather than
# silently moving the panel to another city.

using CSV, DataFrames, JLD, Random, Plots, Plots.Measures, LaTeXStrings, ColorSchemes
gr()

const ROOT    = abspath(joinpath(@__DIR__, "..", "..", ".."))
const OUT     = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "draft", "figures", "panels", "flights")
const SAMPDIR = length(ARGS) >= 2 ? ARGS[2] : joinpath(ROOT, "output", "flights", "postpred")
include(joinpath(ROOT, "models", "flights", "flights.jl"))

const PAIRS  = [5 52; 55 65; 47 70]                      # airport index pairs
const XLIMS  = [(100, 200), (125, 210), (25, 70)]
const TITLES = ["BDL-MCO", "MIA-ORD", "LAS-PHX"]
const T = 99
const NDRAW = 1000

loadchains(stem) = reduce(vcat,
    [load(joinpath(SAMPDIR, "$(stem)mask101chain$(c).jld"), "samples") for c in 101:104])

function main()
    mkpath(OUT)
    f1 = joinpath(SAMPDIR, "MedPoissonD0mask101chain101.jld")
    isfile(f1) || error("missing $f1 -- the Section 7.1 posterior-predictive samples live in output/flights/postpred/")

    samples  = loadchains("MedPoissonD0")     # heterogeneous D_k
    samples2 = loadchains("MedPoissonD1")     # Poisson baseline
    mask_N   = load(f1, "mask")[:, 1]

    ap = CSV.read(joinpath(ROOT, "data", "flights", "airportdata.csv"), DataFrame)
    code = String.(ap.local_code)

    df = CSV.read(joinpath(ROOT, "data", "flights", "flights_final.csv"), DataFrame)
    df = select(df, Not(1))
    Y_N  = convert(Matrix{Int}, Matrix(select(df, 1)))[:, 1]
    I    = convert(Matrix{Int}, Matrix(select(df, 3:4)))
    home_N, away_N = I[:, 1], I[:, 2]
    N = length(home_N)

    # same route construction as runflights_heldout.jl
    pairs = Tuple{Int,Int}[]
    for t1 in 1:T, t2 in 1:T
        any(i -> home_N[i] == t1 && away_N[i] == t2, 1:N) && push!(pairs, (t1, t2))
    end
    rof = Dict(p => i for (i, p) in enumerate(pairs))
    R = length(pairs)

    # the model object is only a dispatch carrier here: sample_likelihood reads mu and D
    # off the stored draws and touches none of the hyperparameters. They are the driver's
    # values (a = 1, a0 = 100, b0 = 10000) so the call is not inventing a different prior.
    model = flights(N, 1, R, 9, 1.0, 100.0, 10000.0, 1.0, 1.0)
    colors = ColorSchemes.tol_light
    alpha_plot = 0.75
    p = plot(layout = (1, 3), size = (700, 300), left_margin = 7mm, bottom_margin = 8mm, dpi = 1000)

    for i in 1:size(PAIRS, 1)
        T1, T2 = PAIRS[i, 1], PAIRS[i, 2]
        rows = [n for n in 1:N if home_N[n] == T1 && away_N[n] == T2 && mask_N[n]]
        isempty(rows) && error("no held-out flights on $(code[T1])-$(code[T2])")
        Ys1 = Y_N[rows]
        R1  = rof[(T1, T2)]
        lab = string(code[T1], "-", code[T2])
        lab == TITLES[i] || @warn "panel $i is $lab, the notebook called it $(TITLES[i])"

        xlab   = i == 2 ? "Minutes" : ""
        ylab   = i == 1 ? "Probability mass" : ""
        yticks = i == 1
        legend = i == 3

        Random.seed!(5)
        postpred = reduce(vcat, [sample_likelihood(model, s["U_R"][R1], Int(s["D_R"][R1]), NDRAW) for s in samples])
        Random.seed!(5)
        postpredbase = reduce(vcat, [sample_likelihood(model, s["U_R"][R1], 1, NDRAW) for s in samples2])

        xs  = sort(unique(postpredbase))
        ys1 = [count(==(v), postpred)     / length(postpred)     for v in xs]
        ys2 = [count(==(v), postpredbase) / length(postpredbase) for v in xs]

        plot!(p, xs, ys2, seriestype = :sticks, linewidth = 1.5, alpha = alpha_plot,
              ylab = ylab, xlab = xlab, label = "", titlefont = font(16), guidefont = font(16),
              xtickfont = font(12), ytickfont = font(12), legendfontsize = 10,
              xlims = XLIMS[i], ylims = (0, 0.13), legend = legend, yticks = yticks,
              subplot = i, grid = false, color = colors[2], title = lab)
        scatter!(p, xs, ys2, markershape = :circle, markersize = 2, label = "Poisson (D=1)",
                 subplot = i, markercolor = colors[2], alpha = alpha_plot,
                 markerstrokewidth = 2, markerstrokecolor = colors[2])
        plot!(p, xs, ys1, seriestype = :sticks, linewidth = 1.5, alpha = alpha_plot,
              xlims = XLIMS[i], ylims = (0, 0.13), label = "", yticks = yticks,
              subplot = i, grid = false, color = colors[1], title = lab)
        scatter!(p, xs, ys1, markershape = :diamond, markersize = 2,
                 label = "Heterogeneous " * L"D_k", subplot = i, markercolor = colors[1],
                 alpha = alpha_plot, markerstrokewidth = 2, markerstrokecolor = colors[1])

        for (j, y) in enumerate(Ys1)
            plot!(p, [y, y], [0, 0.015], lw = 2, lc = :black,
                  label = j == 1 ? "Heldout data" : false, subplot = i)
        end
        println("   $lab: route $R1, $(length(Ys1)) held-out flights")
    end

    out = joinpath(OUT, "panel_a_postpred.pdf")
    savefig(p, out)
    println("-> ", relpath(out, ROOT))
end

main()
