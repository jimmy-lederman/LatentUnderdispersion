# Panels for the negative binomial half (b) of the Section 6.2 figure (fig:recoverpoisson).
#
#   julia --project=analysis/figures_env \
#         analysis/synthetic/recovery/figures/make_negbin_panels.jl [paneldir] [sampledir]
#
# Port of revison_experiments/parameter_recovery_figure_nb.ipynb, cells 2-4. Two pieces per
# true p, laid out in Keynote:
#
#   lines_mean_p<P>.pdf   credible intervals for the implied mean alpha(1-p)/p, three models
#   lines_p_p<P>.pdf      credible intervals for p
#
# Both plot calls are the notebook's, unchanged: red dashed truth, xlims (47.5, 52.5) for
# the mean and p* +/- 0.2 with 0.05 ticks for p, y = 2:4 putting Min at the bottom and Max
# at the top. The notebook set p_i by hand and re-ran; this loops. `save(...)` came from
# JLD and is not how Plots writes a figure; it is savefig.
#
# D = 5 HERE, NOT 3. The sample files are NBSampletype<t>D5<p>.jld and the published figure
# was drawn from them, but Section 6.2's text says "fixed D = 3". The two disagree and this
# script does not paper over it: it reads what the figure was made from and prints the order
# it used. Resolving which is right is an author decision -- see reproduce/MANIFEST.md.
#
# The sampler's "mu" field is ALPHA, not the mean. The plotted quantity is
# alpha(1-p)/p, which is what the figure compares against 50.
#
# Reads output/synthetic/recovery_negbin/NBSampletype<t>D<D><p>.jld

using JLD, Statistics, Plots
gr()

const ROOT    = abspath(joinpath(@__DIR__, "..", "..", "..", ".."))
const OUT     = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "draft", "figures", "panels", "recovery")
const SAMPDIR = length(ARGS) >= 2 ? ARGS[2] : joinpath(ROOT, "output", "synthetic", "recovery_negbin")

const PLIST = [0.25, 0.5, 0.75]
const TYPES = [1, 2, 3]          # 1 = Min (bottom), 2 = Med, 3 = Max (top)
const D     = 5                  # see the header

# the notebook's interval panel, factored out because it is used for both parameters
function interval_panel(median_vec, lower_vec, upper_vec, truth, xlims; xticks = :auto)
    p = vline([truth], color = :red, linestyle = :dash, lw = 2.5)
    plot!(p, median_vec, 2:4,
          seriestype = :scatter,
          xerror = (median_vec - lower_vec, upper_vec - median_vec),
          legend = false, xlabel = "", ylabel = "", grid = false,
          yticks = false, ylab = "", lw = 3.5, color = :black,
          markersize = 5.5, markerstrokewidth = 5,
          xlims = xlims, xticks = xticks, ylims = (1.5, 4.5), dpi = 1000)
    return p
end

function main()
    mkpath(OUT)
    f1 = joinpath(SAMPDIR, "NBSampletype1D$(D)$(PLIST[1]).jld")
    isfile(f1) || error("missing $f1 -- the Section 6.2 NB grid lives in output/synthetic/recovery_negbin/")
    S = length(vcat(load(f1, "samples")...))

    samples = zeros(length(TYPES), length(PLIST), 2, S)
    for type in TYPES, (i, p) in enumerate(PLIST)
        f = joinpath(SAMPDIR, "NBSampletype$(type)D$(D)$(p).jld")
        isfile(f) || error("missing $f")
        samps = vcat(load(f, "samples")...)
        samples[type, i, 1, :] = [s["mu"] * (1 - s["p"]) / s["p"] for s in samps]   # the MEAN
        samples[type, i, 2, :] = [s["p"] for s in samps]
    end

    q(S3, f) = mapslices(x -> quantile(x, f), S3; dims = 3)[:, :, 1]

    # ---- implied mean, truth 50 ----
    Sm = samples[:, :, 1, :]
    lo, hi, md = q(Sm, 0.025), q(Sm, 0.975), q(Sm, 0.5)
    for (i, p) in enumerate(PLIST)
        pl = interval_panel(md[:, i], lo[:, i], hi[:, i], 50, (47.5, 52.5))
        savefig(pl, joinpath(OUT, "lines_mean_p$(p).pdf"))
    end

    # ---- p, truth p* ----
    Sp = samples[:, :, 2, :]
    lo, hi, md = q(Sp, 0.025), q(Sp, 0.975), q(Sp, 0.5)
    for (i, p_star) in enumerate(PLIST)
        xl = (p_star - 0.2, p_star + 0.2)
        pl = interval_panel(md[:, i], lo[:, i], hi[:, i], p_star, xl; xticks = xl[1]:0.05:xl[2])
        savefig(pl, joinpath(OUT, "lines_p_p$(p_star).pdf"))
    end

    println("-> ", relpath(OUT, ROOT))
    println("   $(2*length(PLIST)) panels from $S draws per cell, at D = $D")
    for (i, p) in enumerate(PLIST)
        println("   true p = $p:  mean = ",
                join([string(round(mean(samples[t, i, 1, :]), digits = 2)) for t in TYPES], " / "),
                "   p = ",
                join([string(round(mean(samples[t, i, 2, :]), digits = 3)) for t in TYPES], " / "),
                "   (Min / Med / Max)")
    end
end

main()
