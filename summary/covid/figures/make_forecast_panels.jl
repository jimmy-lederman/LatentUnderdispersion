# The Section 7.2 forecast figure (COVID_forecast): 10-step forecasts for nine counties,
# legend included. This emits the FINISHED figure -- it is what 7_2_covid.tex includes, and
# nothing is assembled in Keynote afterwards.
#
#   julia --project=summary/figures_env \
#         summary/covid/figures/make_forecast_panels.jl [paneldir] [figdata_dir]
#
# Env switches: OUTNAME names the file; LEGEND=0 leaves the tenth cell empty (for the old
# forecast10legend.key route, which supplies its own legend); ROW2TEN=1 fills that cell
# with Castro, TX instead of the legend; TITLEFONT / GUIDEFONT / TICKFONT / LEGENDFONT and
# LEGENDBOX tune the type scale and the legend frame.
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
#   julia --project=. summary/covid/compile_figdata.jl \
#         <grid> output/covid/figdata        # run this ON THE CLUSTER, fetch the CSVs
#
# Verified against that output: the panels match the published figure, Poisson wide and the
# heterogeneous-D arm inside it.
#
# The history line comes from the data matrix rather than the CSV, which carries only the
# forecast window; counties are matched on FIPS, which compile_figdata emits for this.

using CSV, DataFrames, Dates, Plots, Plots.Measures, ColorSchemes, LaTeXStrings
gr()

const ROOT    = abspath(joinpath(@__DIR__, "..", "..", ".."))
const OUT     = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "draft", "figures", "panels", "covid_forecast")
const FIGDATA = length(ARGS) >= 2 ? ARGS[2] : joinpath(ROOT, "output", "covid", "figdata")

const colors = ColorSchemes.tol_light
# TYPE SCALE. The port originally used 9/9/7, which renders about 1.6x smaller than the
# notebook that drew panel10Dlines_eps0.pdf -- measured on both PDFs at matched DPI, the
# "Monroe, IL" title 11.3pt against 17.5pt, on an identical 1000 x 300 pt page. A panel at
# the smaller scale looks wrong the moment it is swapped into forecast10legend.key, whose
# legend text was sized against the larger one, so these reproduce the published figure.
# Raising the tick size also drops the y axis from six labels to the published three.
const TITLEFONT = parse(Int, get(ENV, "TITLEFONT", "14"))
const GUIDEFONT = parse(Int, get(ENV, "GUIDEFONT", "14"))
const TICKFONT  = parse(Int, get(ENV, "TICKFONT",  "10"))
const LEGENDFONT = parse(Int, get(ENV, "LEGENDFONT", "9"))
const DATE1 = Date(2020, 3, 11)        # t = 1 of the data matrix
const PLOTSTART, PLOTEND = 280, 296
# row 1 and row 2 of the published figure, in order, with the y range each row shares
const ROW1 = ["Monroe", "Washington", "Macon", "Stutsman", "Polk"]
# The published layout puts the legend in the tenth cell, so row 2 carries four counties.
# ROW2TEN=1 fills that cell with Castro, TX instead -- useful only if the legend moves.
const ROW2 = parse(Bool, get(ENV, "ROW2TEN", "false")) ?
    ["Jackson", "DeKalb", "Box Butte", "Big Horn", "Castro"] :
    ["Jackson", "DeKalb", "Box Butte", "Big Horn"]
const YL1, YL2 = (2600, 3600), (500, 1100)
# The published panel labels three y ticks per row, not the six the automatic locator picks
# at this type size; the top tick of each range is left unlabelled there as well.
const YT1, YT2 = [2600, 3000, 3400], [500, 750, 1000]

# The drawing below is forecast_panelD.ipynb's cell 2, call for call: the error bars go
# down first and the observed series on top of them, the y label is the space-padded string
# hung off the BOTTOM-left panel rather than the top one, and the only margin is the 5mm on
# the figure. Reproducing that order matters -- drawing the line first puts the bars over
# it, and hanging the label on the top-left panel needs a subplot margin that then clips it.
#
# DAY INDEXING. compile_figdata.jl emits `day` as a column of Ydat = raw[2:end, 5:end],
# while the history line is read from Y = raw[2:end, 4:end]; the two are offset by one
# column. The notebook has no such split -- it indexes one matrix throughout -- so the port
# plotted every error bar one day to the left of the observation it was centred on. Convert
# once, here, and the bars land on their own truth again.
cumidx(day) = day + 1                       # Ydat column -> Y column
caldate(ci) = DateTime(DATE1 + Day(ci - 1)) # Y column -> calendar date

function panel!(plt, idx, d, Yrow, ylims, yt, i, j, title)
    days  = sort(unique(d.day))
    ci    = cumidx.(days)
    dates = caldate.(ci)
    cases = Yrow[ci]

    all_days  = (PLOTSTART-1):PLOTEND
    dates_all = caldate.(all_days)
    xt = j == 2 ?
        (dates_all[2]:Day(7):dates_all[end],
         String.(Dates.format.(collect(dates_all[2]:Day(7):dates_all[end]), "u dd"))) : false
    yticks = i != 1 ? false : yt
    # the leading spaces are the notebook's own hack for centring the label across both rows
    ylab = (i == 1 && j == 2) ? "                   Cumulative cases" : ""

    # arm 1 is the Poisson baseline and is drawn in colors[2]; the order-statistic arm is
    # colors[1]. Getting these the wrong way round inverts the figure's whole point.
    for (arm, col, off) in (("poisson_D1", colors[2], Hour(-3)), ("inferred", colors[1], Hour(3)))
        a = sort(d[d.arm .== arm, :], :day)
        isempty(a) && continue
        @assert a.truth == cases "truth/cases mismatch in $title -- day offset is wrong"
        scatter!(plt, dates .+ off, a.truth,
                 yerror = (a.truth .- a.lo05, a.hi95 .- a.truth),
                 markersize = 0.0001, markercolor = col, markerstrokecolor = col,
                 markerstrokewidth = 6, legend = false, subplot = idx, label = "")
    end

    plot!(plt, dates, cases, subplot = idx, linecolor = :black, label = "",
          title = title, titlefont = font(TITLEFONT), guidefont = font(GUIDEFONT),
          tickfont = font(TICKFONT), legend = false, grid = false,
          ylims = ylims, ylab = ylab)
    scatter!(plt, dates, cases, markersize = 2, markercolor = :black,
             label = "", subplot = idx)

    before = (PLOTSTART-1):(ci[1])
    after  = (ci[end]):PLOTEND
    for seg in (before, after)
        length(seg) < 2 && continue
        plot!(plt, caldate.(seg), Yrow[seg], linecolor = :black, label = "", subplot = idx)
        scatter!(plt, caldate.(seg), Yrow[seg], markercolor = :black, markersize = 2,
                 label = "", subplot = idx)
    end
    plot!(plt, subplot = idx, xticks = xt, yticks = yticks, grid = false)
end

# THE LEGEND, drawn by hand into the tenth cell. The published figure carried it as a
# Keynote text box laid over the panel PDF; drawing it here means this script emits the
# whole figure and nothing has to be assembled afterwards.
#
# Plots' own legend machinery is not used: at this type size its box comes out wider than
# one cell of a 2x5 grid on a 1000pt page and runs off the right edge, and the position is
# only controllable in whole anchors. Shapes and annotations in a unit-square subplot fit
# exactly and are reproducible. Tune with LEGENDFONT / LEGENDBOX if the wording changes.
const LEGMARGIN = (parse(Float64, get(ENV, "LEGLM", "-7")) * mm,
                    parse(Float64, get(ENV, "LEGRM", "0")) * mm)
const LEGBOX = Tuple(parse.(Float64, split(get(ENV, "LEGENDBOX", "0.04,1.0,0.17,0.83"), ",")))

function legendpanel!(plt, idx)
    plot!(plt, subplot = idx, framestyle = :none, xticks = false, yticks = false,
          xlims = (0, 1), ylims = (0, 1), grid = false, legend = false,
          left_margin = LEGMARGIN[1], right_margin = LEGMARGIN[2])
    x0, x1, y0, y1 = LEGBOX
    plot!(plt, Shape([x0, x1, x1, x0], [y0, y0, y1, y1]), subplot = idx,
          fillcolor = :white, linecolor = :black, linewidth = 0.8, label = "")

    rows = ((colors[2], :rect,   6.5, L"\mathrm{Poisson}\ (D_{i,t} = 1)"),
            (colors[1], :rect,   6.5, L"\mathrm{Heterogeneous}\ D_{i,t}"),
            (:black,    :circle, 3.5, "Cases"))
    ys = range(y1 - (y1 - y0) / 6, y0 + (y1 - y0) / 6, length = length(rows))
    xm = x0 + 0.07 * (x1 - x0)
    for ((col, shape, ms, lab), y) in zip(rows, ys)
        scatter!(plt, [xm], [y], subplot = idx, markershape = shape, markersize = ms,
                 markercolor = col, markerstrokewidth = 0, label = "")
        annotate!(plt, x0 + 0.15 * (x1 - x0), y, text(lab, :left, LEGENDFONT),
                  subplot = idx)
    end
end

function main()
    src = joinpath(FIGDATA, "fig9_forecasts.csv")
    isfile(src) || error("""missing $src
        Build it from the eps = 0 campaign first:
          julia --project=. summary/covid/compile_figdata.jl output/covid/infogain_eps0 $FIGDATA
        That grid is produced on the cluster; it is not on this machine.""")
    df = CSV.read(src, DataFrame)
    "lo05" in names(df) || error("$src predates the 5-95% columns -- re-run compile_figdata.jl")
    mkpath(OUT)

    cum  = Matrix(CSV.read(joinpath(ROOT, "data", "covid", "usafull_final.csv"), DataFrame))
    fips = cum[2:end, 2]
    Y    = cum[2:end, 4:end]

    plt = plot(layout = @layout([grid(2, 5)]), size = (1000, 300), dpi = 1000, left_margin = 5mm)
    for (j, names_, ylims, yt, base) in ((1, ROW1, YL1, YT1, 0), (2, ROW2, YL2, YT2, 5))
        for (i, nm) in enumerate(names_)
            d = df[df.county .== nm, :]
            isempty(d) && (@warn "no rows for $nm in $src"; continue)
            r = findfirst(==(first(d.fips)), fips)
            r === nothing && (@warn "FIPS $(first(d.fips)) ($nm) not in the data"; continue)
            panel!(plt, base + i, d, Y[r, :], ylims, yt, i, j, "$nm, $(first(d.state))")
        end
    end

    # The grid is 2x5 but the second row normally has four counties. The published figure
    # fills the spare cell with the legend, which used to be a Keynote text box laid over
    # the panel PDF; drawing it here instead means this script emits the whole figure.
    if length(ROW2) == 5
        # no spare cell to put it in
    elseif parse(Bool, get(ENV, "LEGEND", "true"))
        legendpanel!(plt, 10)
    else
        # LEGEND=0 leaves the cell empty, which is what the Keynote route wants: that
        # file supplies its own legend and would otherwise draw one on top of this.
        plot!(plt, subplot = 10, framestyle = :none, xticks = false, yticks = false,
              legend = false)
    end

    out = joinpath(OUT, get(ENV, "OUTNAME", "forecast_panels.pdf"))
    savefig(plt, out)
    println("-> ", relpath(out, ROOT))
    println("   $(length(ROW1)) + $(length(ROW2)) county panels from $(nrow(df)) forecast rows")
end

main()
