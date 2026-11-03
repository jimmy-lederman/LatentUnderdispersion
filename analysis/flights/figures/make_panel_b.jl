# Panel (b) of the Section 7.1 figure: posterior mean of D_k by direction of travel.
#
#   julia --project=analysis/figures_env analysis/flights/figures/make_panel_b.jl [paneldir]
#
# Port of the cell in figures/flights/structure/Dstructure/makeflightplot.ipynb that wrote
# meanDrevision.pdf. The groupedhist call below is the notebook's, unchanged: same stacked
# bar position, same 1:0.25:8 bins, same crimson/royalblue palette, same 290x300 canvas and
# ylim, same axis labels. Only the input changed -- routesdf.csv now comes from
# export_route_data.jl rather than from the notebook's own ad-hoc .jld files.
#
# Reads  <paneldir>/routesdf.csv   (default draft/figures/panels/flights/)
# Writes <paneldir>/panel_b_meanD.pdf

using CSV, DataFrames, StatsPlots, Colors, LaTeXStrings

const ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
const DIR  = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "draft", "figures", "panels", "flights")

src = joinpath(DIR, "routesdf.csv")
isfile(src) || error("missing $src -- run analysis/flights/figures/export_route_data.jl first")
routes_R5df = CSV.read(src, DataFrame)

red_color  = colorant"crimson"
blue_color = colorant"royalblue"

@df routes_R5df groupedhist(:Dmean,
    group = :westward,
    palette = [blue_color, red_color],
    bar_position = :stack,
    bins = 1:.25:8,
    legendfontsize = 13,
    guidefont = font(15),
    titlefontsize = 14,
    tickfont = font(10),
    ytickfont = font(10),
    xlabel = "Posterior mean of " * L"D_k",
    ylabel = "Count",
    title = "",
    grid = false,
    dpi = 1000,
    size = (290, 300),
    ylim = (0, 150)
)

out = joinpath(DIR, "panel_b_meanD.pdf")
savefig(out)
println("-> ", relpath(out, ROOT))
