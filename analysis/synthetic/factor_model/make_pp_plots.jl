# PP plots (empirical CDF vs empirical CDF) for every scalar parameter of the
# STAR-NN Geweke/Schein validation runs, using the same pplot construction as
# the existing sampler tests (models/STARmodels/debugSTARMF.ipynb, cell 3).
#
# Reads the forward/backward CSVs exported by export_qq_samples.jl /
# export_qq_controls.jl from qq_plots/data/<run>/ and writes one grid figure
# per (run, parameter block) to pp_plots/.
#
# Run with the DEFAULT Julia environment (Plots/Interpolations are not in the
# project env):  julia revision2_experiments/star_nonneg/make_pp_plots.jl

ENV["GKSwstype"] = "100"  # headless GR: prevents the gksqt helper process,
                          # which otherwise holds stdout open after exit and
                          # hangs piped invocations (e.g. `julia ... | tail`)
println("loading packages..."); flush(stdout)
@time using Plots
@time using Interpolations
@time using StatsBase
using DelimitedFiles
println("packages loaded"); flush(stdout)

# same construction as pplot() in models/STARmodels/debugSTARMF.ipynb, minus
# the `fun` reduction: here each CSV column is already a scalar parameter
function pp_curve(fsamples, bsamples)
    fs = sort(fsamples)
    bs = sort(bsamples)
    empirical_cdf1 = (1:length(fs)) ./ length(fs)
    empirical_cdf2 = (1:length(bs)) ./ length(bs)
    interp_cdf2 = LinearInterpolation(bs, empirical_cdf2, extrapolation_bc=Line())
    theoretical_probs2 = clamp.(interp_cdf2(fs), 0, 1)
    return empirical_cdf1, theoretical_probs2
end

function pp_panel(fsamples, bsamples, title)
    x, y = pp_curve(fsamples, bsamples)
    # 95% two-sample KS acceptance band: a correct sampler stays inside it
    # (up to multiple-comparisons slack across panels)
    n1, n2 = length(fsamples), length(bsamples)
    band = 1.358 * sqrt((n1 + n2) / (n1 * n2))
    p = plot([0, 1], [0, 1], ribbon=band, fillalpha=0.15, color=:gray,
             linestyle=:dash, label="", title=title, titlefontsize=8,
             xlabel="", ylabel="", tickfontsize=6)
    plot!(p, x, y, label="", lw=1.5, color=1)
    return p
end

datadir = joinpath(@__DIR__, "qq_plots", "data")
outdir = joinpath(@__DIR__, "pp_plots")
mkpath(outdir)

for run in sort(readdir(datadir))
    d = joinpath(datadir, run)
    isdir(d) || continue
    fraw, fhead = readdlm(joinpath(d, "forward.csv"), ',', header=true)
    braw, ~ = readdlm(joinpath(d, "backward.csv"), ',', header=true)
    cols = vec(fhead)

    ucols = findall(c -> startswith(c, "U_"), cols)
    vcols = findall(c -> startswith(c, "V_"), cols)
    scol = findfirst(==("sigma2"), cols)

    for (name, idxs, ncols) in [("U", ucols, 6), ("V", vcols, 5)]
        panels = [pp_panel(Float64.(fraw[:, i]), Float64.(braw[:, i]), cols[i]) for i in idxs]
        nrows = ceil(Int, length(panels) / ncols)
        plt = plot(panels..., layout=(nrows, ncols),
                   size=(230 * ncols, 240 * nrows),
                   plot_title="$run: $name entries (PP: forward vs backward CDF)",
                   plot_titlefontsize=11)
        @time savefig(plt, joinpath(outdir, "$(run)_$(name).png"))
        println("wrote pp_plots/$(run)_$(name).png"); flush(stdout)
    end

    s2f = Float64.(fraw[:, scol]); s2b = Float64.(braw[:, scol])
    plt = plot(pp_panel(s2f, s2b, "sigma2"),
               pp_panel(log.(s2f), log.(s2b), "log(sigma2)"),
               layout=(1, 2), size=(640, 300),
               plot_title="$run: sigma2 (PP)", plot_titlefontsize=11)
    savefig(plt, joinpath(outdir, "$(run)_sigma2.png"))
    println("wrote pp_plots/$(run)_sigma2.png")
end
