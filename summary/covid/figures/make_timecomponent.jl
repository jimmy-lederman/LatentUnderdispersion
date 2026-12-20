# Section 7.2 structure figure: the phi_{k,t} time panels.
#   julia --project=summary/figures_env summary/covid/figures/make_timecomponent.jl

using CSV, DataFrames, Plots, Dates, Plots.Measures

const HERE = @__DIR__
# The sample inputs now live under output/, with every other run output, rather than
# beside this script. STRUCTDIR still overrides.
indir  = get(ENV, "STRUCTDIR",
             abspath(joinpath(HERE, "..", "..", "..", "output", "covid", "structure", "full_samples_eps0")))
# Panels go to draft/figures/panels/, with the other pieces that get assembled.
outpdf = get(ENV, "OUTPDF",
             (d = abspath(joinpath(HERE, "..", "..", "..", "draft", "figures",
                                   "panels", "covid_structure"));
              mkpath(d); joinpath(d, "phi_panels.pdf")))

# VFILE lets a different run's phi matrix be plotted without copying the script. The K=3
# K-grid run writes revision_V_KM.csv; the published eps=0 grid wrote revision_V_KM5D.csv.
vfile = get(ENV, "VFILE", "revision_V_KM5D.csv")
V_KM = Matrix(CSV.read(joinpath(indir, vfile), DataFrame))
K, M = size(V_KM)

date1 = Date(2020, 3, 12)                 # t = 1 is the second data column; see note 1
dates = date1 .+ Day.(0:M-1)
date2 = dates[end]
@assert date2 == Date(2020, 12, 31) "expected the series to end 31 Dec, got $date2"

klist = haskey(ENV, "KLIST") ? parse.(Int, split(ENV["KLIST"], ",")) :
        (K == 5 ? [1, 2, 4] : sort(1:K, by = k -> argmax(V_KM[k, :])))
peaks = [argmax(V_KM[k, :]) for k in klist]
println("factors plotted (peak-ordered index => peak date, max phi):")
for (k, p) in zip(klist, peaks)
    println("  k=$k  $(dates[p])  $(round(maximum(V_KM[k, :]), sigdigits=4))")
end

function autoylim(v)
    step = 10.0 ^ floor(log10(v / 3))
    step * ceil(v * 1.2 / (3 * step)) * 3
end
ylim = haskey(ENV, "YLIM") ? parse(Float64, ENV["YLIM"]) :
       (K == 5 ? 1.2e5 : autoylim(maximum(V_KM[klist, :])))
fmt(x) = x == 0 ? "0" : x >= 1e3 ? string(round(Int, x / 1e3), "k") : string(round(Int, x))
yt   = (collect(range(0, ylim, length = 4)), fmt.(collect(range(0, ylim, length = 4))))
println("shared ylim $(ylim); largest plotted factor is $(round(maximum(V_KM[klist, :]), sigdigits=4))")
@assert maximum(V_KM[klist, :]) <= ylim "a plotted factor exceeds the ylim and would be clipped"

linewidth = 5
tickfontsize = 15
color1 = "red"
xticks = (date1:Day(36):date2, String.(Dates.format.(collect(date1:Day(36):date2), "u")))

function panel(k; first = false)
    timek = V_KM[k, :]
    p = plot(dates, timek, legend = false, ylims = (0, ylim), dpi = 1000, color = color1,
             lw = linewidth, grid = false, xlabel = "", ylabel = "", xticks = xticks,
             yticks = first ? yt : false, guidefont = font(16),
             xtickfont = font(tickfontsize), ytickfont = font(tickfontsize),
             bottom_margin = first ? 15mm : 0mm)
    plot!(p, vcat(dates, reverse(dates)), vcat(timek, zeros(length(timek))),
          seriestype = :shape, fillcolor = :red, alpha = 0.3, label = "", linecolor = :red)
    return p
end

p1 = panel(klist[1]; first = true)
p2 = panel(klist[2])
p3 = panel(klist[3])
pright = plot(legend = false, grid = false, framestyle = :none, xticks = [], yticks = [])

main_width  = 0.32
right_width = 1.0 - main_width * 3
layout = grid(1, 4, widths = [right_width, main_width, main_width, main_width])

plot(pright, p1, p2, p3, layout = layout, layout_spacing = 5mm, dpi = 1000, size = (1550, 250))
savefig(outpdf)
println("wrote $outpdf")
