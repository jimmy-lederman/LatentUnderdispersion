# The Section 7.2 forecast figure (COVID_forecast): 10-step forecasts for nine counties.
#
#   julia --project=analysis/figures_env \
#         analysis/covid/figures/make_forecast_panels.jl [paneldir] [figdata_dir]
#
# Port of the plotting cell of figures/covid/forecast_predictive/forecast_panelD.ipynb --
# tol_light colours, each day a pair of vertical 5-95% error bars offset by +/- 3 hours so
# the two arms do not overlap, the observed series in black through the middle, a 2x5 grid
# at 1000x300 with x ticks every 7 days and y ticks on the left column only.
#
# WHAT IT READS, AND WHY NOT THE CHAINS. The notebook forecast from posterior samples with
# predict_x. The chains still on this machine are the February covid2gamma/covid4gamma runs,
# and they are NOT what the published figure came from -- building the panel from them comes
# out with the two arms' widths INVERTED. panel10Dlines_eps0.pdf is dated 2 November and was
# drawn from the eps = 0 information-gain campaign, which lives on the cluster: 30 cells x 4
# chains, 123 GB of diag_chain<N>.jld under /net/scratch/$USER/orderstats/infogain_eps0.
#
# So this reads the derived quantiles instead, which are 14 KB rather than 123 GB:
#
#   julia --project=. analysis/covid/revision2/compile_figdata.jl \
#         <grid> output/covid/figdata        # run this ON THE CLUSTER, fetch the CSVs
#
# Verified against that output: the panels match the published figure, Poisson wide and the
# heterogeneous-D arm inside it.
#
# The history line comes from the data matrix rather than the CSV, which carries only the
# forecast window; counties are matched on FIPS, which compile_figdata emits for this.

using CSV, DataFrames, Dates, Plots, Plots.Measures, ColorSchemes
gr()

const ROOT    = abspath(joinpath(@__DIR__, "..", "..", ".."))
const OUT     = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "draft", "figures", "panels", "covid_forecast")
const FIGDATA = length(ARGS) >= 2 ? ARGS[2] : joinpath(ROOT, "output", "covid", "figdata")

const colors = ColorSchemes.tol_light
const DATE1 = Date(2020, 3, 11)        # t = 1 of the data matrix
const PLOTSTART, PLOTEND = 280, 296
# row 1 and row 2 of the published figure, in order, with the y range each row shares
const ROW1 = ["Monroe", "Washington", "Macon", "Stutsman", "Polk"]
const ROW2 = ["Jackson", "DeKalb", "Box Butte", "Big Horn"]
const YL1, YL2 = (2600, 3600), (500, 1100)

function panel!(plt, idx, d, Yrow, ylims, show_x, show_y, title)
    days  = sort(unique(d.day))
    dates = DateTime.([DATE1 + Day(i - 1) for i in days])
    all_days  = (PLOTSTART-1):PLOTEND
    dates_all = DateTime.([DATE1 + Day(i - 1) for i in all_days])
    xt = show_x ?
        (dates_all[2]:Day(7):dates_all[end],
         String.(Dates.format.(collect(dates_all[2]:Day(7):dates_all[end]), "u dd"))) : false

    plot!(plt, dates_all, Yrow[all_days], color = :black, lw = 1.2, label = "",
          subplot = idx, legend = false, grid = false, ylims = ylims, xticks = xt,
          yticks = show_y != false, title = title, titlefont = font(9),
          ylab = show_y == :span ? "Cumulative cases" : "", guidefont = font(9),
          tickfont = font(7), left_margin = show_y == :span ? 9mm : 0mm)

    # arm 1 is the Poisson baseline and is drawn in colors[2]; the order-statistic arm is
    # colors[1]. Getting these the wrong way round inverts the figure's whole point.
    for (arm, col, off) in (("poisson_D1", colors[2], Hour(-3)), ("inferred", colors[1], Hour(3)))
        a = sort(d[d.arm .== arm, :], :day)
        isempty(a) && continue
        scatter!(plt, dates .+ off, a.truth,
                 yerror = (a.truth .- a.lo05, a.hi95 .- a.truth),
                 markersize = 0.0001, markercolor = col, markerstrokecolor = col,
                 markerstrokewidth = 6, legend = false, subplot = idx, label = "")
    end
    scatter!(plt, dates_all, Yrow[all_days], color = :black, markersize = 1.6,
             label = "", subplot = idx)
end

function main()
    src = joinpath(FIGDATA, "fig9_forecasts.csv")
    isfile(src) || error("""missing $src
        Build it from the eps = 0 campaign first:
          julia --project=. analysis/covid/revision2/compile_figdata.jl output/covid/infogain_eps0 $FIGDATA
        That grid is produced on the cluster; it is not on this machine.""")
    df = CSV.read(src, DataFrame)
    "lo05" in names(df) || error("$src predates the 5-95% columns -- re-run compile_figdata.jl")
    mkpath(OUT)

    cum  = Matrix(CSV.read(joinpath(ROOT, "data", "covid", "usafull_final.csv"), DataFrame))
    fips = cum[2:end, 2]
    Y    = cum[2:end, 4:end]

    plt = plot(layout = @layout([grid(2, 5)]), size = (1000, 300), dpi = 1000, left_margin = 5mm)
    for (row, names_, ylims, show_x, base) in ((1, ROW1, YL1, false, 0), (2, ROW2, YL2, true, 5))
        for (i, nm) in enumerate(names_)
            d = df[df.county .== nm, :]
            isempty(d) && (@warn "no rows for $nm in $src"; continue)
            r = findfirst(==(first(d.fips)), fips)
            r === nothing && (@warn "FIPS $(first(d.fips)) ($nm) not in the data"; continue)
            panel!(plt, base + i, d, Y[r, :], ylims, show_x,
                   i == 1 ? (row == 1 ? :span : true) : false,
                   "$nm, $(first(d.state))")
        end
    end

    # the grid is 2x5 but the second row has four counties; blank the spare cell rather
    # than leave an empty set of axes in the corner of the slide
    plot!(plt, subplot = 10, framestyle = :none, xticks = false, yticks = false, legend = false)

    out = joinpath(OUT, "forecast_panels.pdf")
    savefig(plt, out)
    println("-> ", relpath(out, ROOT))
    println("   $(length(ROW1)) + $(length(ROW2)) county panels from $(nrow(df)) forecast rows")
end

main()
