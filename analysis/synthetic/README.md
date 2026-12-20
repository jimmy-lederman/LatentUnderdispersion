# Synthetic experiments

The simulation studies in Section 6 and Appendix D. None of them uses a case-study dataset;
each generates its own data.

| folder | draft | what |
|---|---|---|
| `recovery/` | §6.2 | parameter recovery for univariate Poisson and negative binomial order statistic models |
| `factor_model/` | §6.3, D.1–D.2 | the factor-model study: 4 data-generating processes x 8 models x 250 seeds (design C, the revision-2 staircase) |
| `factor_model/sparse_priors/` | D.3 | the cost of losing conjugacy under sparse priors — same models and machinery, so it sits inside the factor-model experiment |

## recovery/ — Section 6.2

Does a Poisson or negative binomial order statistic model recover the parameters of data
drawn from its own likelihood? Univariate, 500 points per cell, Min / Med / Max. Runs
locally; no cluster.

```bash
julia --project=. analysis/synthetic/recovery/run_recovery_poisson.jl   # D in {1,5,9}, mu = 50
julia --project=. analysis/synthetic/recovery/run_recovery_negbin.jl    # p in {.25,.5,.75}, D = 3
julia --project=. summary/synthetic/recovery/summarize_recovery.jl
```

Each driver takes an optional output directory; the default is
`output/synthetic/recovery_{poisson,negbin}/`. The summarizer writes
`draft/tables/recovery_poisson.tex` and `recovery_negbin.tex`. Run them one at a time — two
concurrent Julia processes on one machine are far slower than twice one.

Both were ported from `revison_experiments/parameter_recovery{,_nb}.ipynb`, where this
experiment was originally run. The design is unchanged except that the drivers now set a
seed and the negative binomial grid is pinned at D = 5, matching the samples the published
figure came from.

Two things to know before reading the output:

* **The Min models are supposed to look bad.** D is initialized at 1 and moves the mean and
  the dispersion together, so a Min chain cannot climb away from it. The draft's Section 6.2
  argument is built on exactly that.
* **The negative binomial sampler's `mu` field holds alpha, not the mean.** The quantity to
  compare against 50 is `alpha (1 - p) / p`, which is what the summarizer reports.
* **The negative binomial grid is at D = 5**, which is what the published figure was drawn
  from; Section 6.2's text said D = 3 until 3 Nov 2026 and was corrected.

## factor_model/ — Section 6.3 and Appendix D.1–D.2

A cluster campaign with its own SLURM array, task driver and recomputation passes.

| path | what |
|---|---|
| `factor_model/gen/make_datasets_stair.R` | generates the four data-generating processes |
| `factor_model/sweep/cell_lib.jl` | the shared fit library every cell runs through |
| `factor_model/sweep/run_task_b.jl` | the 8000-cell sweep; `cell_lib.jl` computes the diagnostics as each cell finishes |
| `summary/synthetic/factor_model/make_tables.py` | Table 1 and Table D.1 |
| `summary/synthetic/factor_model/results_stair.csv` | the sweep, packed: one row per cell, every column both tables need |
| `summary/synthetic/factor_model/figures/make_inforate_fig.py` | the Section 6.3 figure |

That is the whole of it. The campaign ran in three designs and **design C, the staircase,
is what the paper reports** — `make_tables.py --design C` reproduces both draft tables.
Design A is the submitted revision-1 sweep and design B an intermediate one on disjoint
supports; neither is reported, and neither one's data or generator is in this tree, so
`--design A` and `--design B` work only against an archive that still has them.

Design C differs from the earlier two on Theta: the three factor supports overlap in a
staircase (1:11, 6:18, 14:20 wrapping to 1:6) rather than partitioning the rows, and all
four DGPs share one Theta base shape so they differ only in the conditional law of Y.
`make_datasets_stair.R` documents why.

The per-cell results of the reported sweep ship packed as `results_stair.csv`, so the
tables regenerate from a clone without touching a cluster. The simulated datasets and the
posterior samples behind the data figure (65 MB) do not ship; re-running
`make_datasets_stair.R` reproduces the first. The validation and investigation work behind the section — Geweke and
Schein tests, the floor/ceil check, the capacity analysis — is kept out of this tree: it
produces nothing in the paper and nothing in the draft cites it.

## factor_model/sparse_priors/ — Appendix D.3

```bash
python3 summary/synthetic/sparse_priors/make_sparse_table.py
```

Six files, one path:

| file | what |
|---|---|
| `make_sparse_data.jl` | generates the sparse DGP, 25 seeds (writes to `output/`) |
| `sparse_lib.jl` | the fit library: builds each model at concentration `a = c` |
| `run_task_sparse.jl` + `submit_sparse.sbatch` | the grid |
| `make_sparse_table.py` | Table D.3 |
| `results_b.csv` | the grid, packed |

`submit_sparse.sbatch` pins `--constraint=a100`. Table D.3's two wall-clock columns are
meaningless across node classes — the spread between classes exceeds the spread between
the samplers being compared — so the whole grid has to be measured on one class. Run it
unpinned and the timings are not reportable.

The table reports the `SparsePois` dataset only. The generator can also write a
higher-count twin and a well-specified "matched" design; neither appears in the paper, and
the matched generator is in `tests/factor_model/`.
