# Synthetic experiments

The simulation studies in Section 6 and Appendix D. None of them uses a case-study dataset;
each generates its own data.

| folder | draft | what |
|---|---|---|
| `recovery/` | §6.2 | parameter recovery for univariate Poisson and negative binomial order statistic models |
| `factor_model/` | §6.3, D.1–D.2 | the factor-model study: 4 data-generating processes x 8 models x 100 seeds |
| `factor_model/sparse_priors/` | D.3 | the cost of losing conjugacy under sparse priors — same models and machinery, so it sits inside the factor-model experiment |

## recovery/ — Section 6.2

Does a Poisson or negative binomial order statistic model recover the parameters of data
drawn from its own likelihood? Univariate, 500 points per cell, Min / Med / Max. Runs
locally; no cluster.

```bash
julia --project=. analysis/synthetic/recovery/run_recovery_poisson.jl   # D in {1,5,9}, mu = 50
julia --project=. analysis/synthetic/recovery/run_recovery_negbin.jl    # p in {.25,.5,.75}, D = 3
julia --project=. analysis/synthetic/recovery/summarize_recovery.jl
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
| `gen/make_datasets.R` | generates the four data-generating processes |
| `cluster/cell_lib.jl` | the shared fit library every cell runs through |
| `cluster/run_task_b.jl` + `submit_array_b.sbatch` | the 8000-cell sweep; `cell_lib.jl` computes the diagnostics as each cell finishes |
| `cluster/make_tables.py` | Table 1 and Table D.1 |
| `cluster/results_b.csv` | the sweep, packed: one row per cell, every column both tables need |
| `figures/make_factorfig.py` | the Section 6.3 figure |
| `cluster/setup_cluster.sh` | one-time cluster setup |

That is the whole of it. The campaign ran in two designs; **design B is what the paper
reports** and the only one kept here. Design A is the submitted revision-1 sweep — its
driver scripts are in `tests/factor_model/`, and its per-cell results are not in this tree,
so `make_tables.py --design A` works only against an archive that still has them.

The per-cell results of the reported design-B sweeps ship packed as
`cluster/results_b.csv`, so the tables regenerate from a clone without touching
a cluster. The simulated datasets and the posterior samples behind the figure
(`cluster/figsamples_b/`, 65 MB) do not ship; re-running `gen/make_datasets.R` reproduces
the first. The validation and investigation work behind the section — Geweke and
Schein tests, the floor/ceil check, the capacity analysis — is kept out of this tree: it
produces nothing in the paper and nothing in the draft cites it.

## factor_model/sparse_priors/ — Appendix D.3

```bash
python3 analysis/synthetic/factor_model/sparse_priors/make_sparse_table.py
```

Eight files, one path:

| file | what |
|---|---|
| `make_sparse_data.jl` | generates the sparse DGP, 25 seeds (writes to `output/`) |
| `sparse_lib.jl` | the fit library: builds each model at concentration `a = c` |
| `run_task_sparse.jl` + `submit_sparse.sbatch` | the grid |
| `submit_a1.sbatch` | the `a = 1` re-run |
| `make_sparse_table.py` | Table D.3 |
| `results_b.csv`, `results_b_a1_closedform.csv` | the two grids, packed |

Both packed grids are needed. `results_b_a1_closedform` looks superseded and is not:
the `a = 1` re-run landed on faster nodes, and `make_sparse_table.py` uses MH at `a = 1`
as a hardware probe to correct the two wall-clock columns, because MH accepts 100% of its
proposals there and so reproduces the conjugate sampler's ESS to within 0.1%.

The table reports the `SparsePois` dataset only. The generator can also write a
higher-count twin and a well-specified "matched" design; neither appears in the paper, and
the matched generator is in `tests/factor_model/`.
