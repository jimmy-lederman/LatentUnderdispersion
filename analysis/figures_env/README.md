# Figure environment

A second Julia environment, holding only what the panel scripts need to draw.

The panel scripts are ports of the notebooks that made the published figures, and those
notebooks used Plots.jl (GR), StatsPlots, ColorSchemes and LaTeXStrings. None of that is
needed to fit a model, and GR is a slow build, so it is kept out of the main `Project.toml`
that reviewers instantiate to run the experiments.

```bash
julia --project=analysis/figures_env -e 'using Pkg; Pkg.instantiate()'
```

Every panel script that draws something runs under this environment; the scripts that only
export CSVs run under the main one. `reproduce/make_figures.sh` uses the right one for each
step, so normally you do not have to think about it.

The two map panels (flights (c), the COVID county maps) are Python and use plotly, which is
not managed here.
