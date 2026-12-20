# Synthetic experiments

The simulation studies in Section 6 and Appendix D. None of them uses a case-study dataset;
each generates its own data.

| folder | draft | what |
|---|---|---|
| `recovery/` | §6.2 | parameter recovery for univariate Poisson and negative binomial order statistic models |
| `factor_model/` | §6.3, D.1–D.2 | the factor-model study: 4 data-generating processes x 8 models x 250 seeds |
| `factor_model/sparse_priors/` | D.3 | the cost of losing conjugacy under sparse priors; same models and machinery, so it sits inside the factor-model experiment |

## recovery/ — Section 6.2

Does a Poisson or negative binomial order statistic model recover the parameters of data
drawn from its own likelihood? Univariate, 500 points per cell, Min / Med / Max. Runs
locally; no cluster.

```bash
julia --project=. analysis/synthetic/recovery/run_recovery_poisson.jl   # D in {1,5,9}, mu = 50
julia --project=. analysis/synthetic/recovery/run_recovery_negbin.jl    # p in {.25,.5,.75}, D = 5
julia --project=. summary/synthetic/recovery/summarize_recovery.jl
```

Each driver takes an optional output directory; the default is
`output/synthetic/recovery_{poisson,negbin}/`. The summarizer writes
`draft/tables/recovery_poisson.tex` and `recovery_negbin.tex`. Run them one at a time.

Three things to know before reading the output:

* **The Min models are supposed to look bad.** D is initialized at 1 and moves the mean and
  the dispersion together, so a Min chain cannot climb away from it. Section 6.2's argument
  is built on exactly that.
* **The negative binomial sampler's `mu` field holds alpha, not the mean.** The quantity to
  compare against 50 is `alpha (1 - p) / p`, which is what the summarizer reports.
* **The negative binomial grid is at D = 5**, which is what the published figure was drawn
  from. Section 6.2's text said D = 3 until 3 Nov 2026 and was corrected.

## factor_model/ — Section 6.3 and Appendix D.1–D.2

A cluster campaign with its own SLURM array and task driver.

| path | what |
|---|---|
| `factor_model/gen/make_datasets_stair.R` | generates the four data-generating processes |
| `factor_model/sweep/cell_lib.jl` | the shared fit library every cell runs through, and the per-cell diagnostics |
| `factor_model/sweep/run_task.jl` | the 8000-cell sweep |
| `summary/synthetic/factor_model/results_stair.csv` | the sweep, packed: one row per cell, every column both tables need |
| `summary/synthetic/factor_model/make_tables.py` | Table 1 and Table D.1 |
| `summary/synthetic/factor_model/figures/make_inforate_fig.py` | Figure 7, the information rate |
| `summary/synthetic/factor_model/figures/make_factorfig.py` | Figure 8, the factor loadings |

`make_tables.py` and `make_inforate_fig.py` reproduce their outputs from the packed results
with no cluster. Figure 8 additionally needs the posterior samples under
`output/synthetic/factor_model/`, which are 65 MB and do not ship.

The reported design puts the three factor supports in an overlapping staircase (1:11,
6:18, 14:20 wrapping to 1:6) rather than partitioning the rows, and gives all four DGPs one
Theta base shape so they differ only in the conditional law of Y. Re-running
`make_datasets_stair.R` reproduces the datasets.

Earlier revisions of this study ran on a different support geometry. That data, its
generator and its results are not in this tree, and nothing in the paper is built from them.

## factor_model/sparse_priors/ — Appendix D.3

```bash
python3 summary/synthetic/sparse_priors/make_sparse_table.py
```

| file | what |
|---|---|
| `make_sparse_data.jl` | generates the sparse DGP, 25 seeds (writes to `output/`) |
| `sparse_lib.jl` | the fit library: builds each model at concentration `a = c` |
| `run_task_sparse.jl` | one array task of the grid |
| `summary/synthetic/sparse_priors/make_sparse_table.py` | Table D.3 |
| `summary/synthetic/sparse_priors/results_b.csv` | the grid, packed |

Table D.3's two wall-clock columns are not comparable across node classes: the spread
between classes exceeds the spread between the samplers being compared. The published grid
was therefore pinned to a single node class. Run it unpinned and the timings are not
reportable.

The table reports the `SparsePois` dataset only. The generator can also write a
higher-count twin and a well-specified "matched" design; neither appears in the paper.
