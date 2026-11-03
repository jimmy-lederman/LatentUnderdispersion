# Panels for the Poisson half (a) of the Section 6.2 figure (fig:recoverpoisson).
#
#   julia --project=analysis/figures_env \
#         analysis/synthetic/recovery/figures/make_poisson_panels.jl [paneldir] [sampledir]
#
# Port of revison_experiments/parameter_recovery_figure.ipynb, cells 2-5. The notebook
# produced two kinds of piece per true order D, which were then laid out in Keynote:
#
#   lines_D_<d>.pdf          credible intervals for mu, the three models stacked
#   hist_no_tick_t<t>d<d>.pdf  posterior over D for one model
#
# Both plot calls below are the notebook's, unchanged -- same red dashed truth line at
# mu = 50, same xlims (38, 52.5), same lightcoral bars with a 2.5pt black edge, same
# 175x100 canvas, same 0:.5:1 y ticks. Three things are no longer hand-edited:
#
#   * the notebook set t and d by hand and re-ran; this loops over all nine cells.
#   * `save(...)` came from JLD and is not how Plots writes a figure; it is savefig.
#   * x ticks appear on the BOTTOM histogram of each block only, which is how the
#     published figure reads. The notebook had only the no-tick variant and the ticked
#     one was made by editing the cell.
#
# y = 2:4 maps model 1 (Min) to the bottom and 3 (Max) to the top, which is the order the
# published figure uses. Do not "sort" it.
#
# Reads output/synthetic/recovery_poisson/PoissonSampletype<t>D<D>.jld

using JLD, Statistics, StatsBase, Plots
gr()

const ROOT    = abspath(joinpath(@__DIR__, "..", "..", "..", ".."))
const OUT     = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "draft", "figures", "panels", "recovery")
const SAMPDIR = length(ARGS) >= 2 ? ARGS[2] : joinpath(ROOT, "output", "synthetic", "recovery_poisson")

const DLIST = [1, 5, 9]
const TYPES = [1, 2, 3]          # 1 = Min (bottom), 2 = Med, 3 = Max (top)

function main()
    mkpath(OUT)
    # samples[type, d, 1, :] = mu draws, [.., 2, :] = D draws -- the notebook's layout
    first_f = joinpath(SAMPDIR, "PoissonSampletype1D1.jld")
    isfile(first_f) || error("missing $first_f -- the Section 6.2 Poisson grid lives in output/synthetic/recovery_poisson/")
    S = length(vcat(load(first_f, "samples")...))
    samples = zeros(length(TYPES), length(DLIST), 2, S)
    for type in TYPES, (d, D) in enumerate(DLIST)
        f = joinpath(SAMPDIR, "PoissonSampletype$(type)D$(D).jld")
        isfile(f) || error("missing $f")
        samps = vcat(load(f, "samples")...)
        samples[type, d, 1, :] = [s["mu"] for s in samps]
        samples[type, d, 2, :] = [s["D"]  for s in samps]
    end

    # ---- interval panels: one per true D, three models stacked ----
    Smu   = samples[:, :, 1, :]
    lower = mapslices(x -> quantile(x, 0.025), Smu; dims = 3)[:, :, 1]
    upper = mapslices(x -> quantile(x, 0.975), Smu; dims = 3)[:, :, 1]
    med   = mapslices(x -> quantile(x, 0.5),   Smu; dims = 3)[:, :, 1]

    for d in eachindex(DLIST)
        lower_vec, upper_vec, median_vec = lower[:, d], upper[:, d], med[:, d]
        p = vline([50], color = :red, linestyle = :dash, lw = 2.5)
        plot!(p, median_vec, 2:4,
              seriestype = :scatter,
              xerror = (median_vec - lower_vec, upper_vec - median_vec),
              legend = false, xlabel = "", ylabel = "", grid = false,
              yticks = false, ylab = "", lw = 3.5, color = :black,
              markersize = 5.5, markerstrokewidth = 5,
              xlims = (38, 52.5), ylims = (1.5, 4.5), dpi = 1000)
        savefig(p, joinpath(OUT, "lines_D_$(DLIST[d]).pdf"))
    end

    # ---- D posterior panels: one per (model, true D) ----
    for type in TYPES, (d, D) in enumerate(DLIST)
        x = samples[type, d, 2, :]
        edges   = minimum(x)-0.5 : 1 : maximum(x)+0.5
        h       = fit(Histogram, x, edges)
        centers = edges[1:end-1] .+ 0.5
        counts  = h.weights
        idx     = counts .> 0
        bottom  = type == 1                      # only the bottom panel carries x ticks
        b = bar(centers[idx], counts[idx] ./ sum(counts),
                bar_width = 1, color = :lightcoral, linecolor = :black, linewidth = 2.5,
                legend = false, xticks = bottom ? (1:2:15) : nothing, yticks = 0:.5:1,
                xlims = (0, 15), grid = false, ylims = (0, 1.05), size = (175, 100))
        savefig(b, joinpath(OUT, "hist_t$(type)_D$(D).pdf"))
    end

    println("-> ", relpath(OUT, ROOT))
    println("   $(length(DLIST)) interval panels + $(length(TYPES)*length(DLIST)) D-posterior panels, from $S draws per cell")
    for (d, D) in enumerate(DLIST)
        println("   true D = $D:  P(D = $D) = ",
                join([string(round(mean(samples[t, d, 2, :] .== D), digits = 3)) for t in TYPES], " / "),
                "   (Min / Med / Max)")
    end
end

main()
