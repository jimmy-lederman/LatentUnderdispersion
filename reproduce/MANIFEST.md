# Table and figure provenance

Every numbered float in `draft/revision2.tex`, with the command that produces it.

**Tables.** Every table in the paper is one file in `draft/tables/`, holding the `tabular`
environment and nothing else. The float, `\caption` and `\label` live in the section that
`\input`s it, so a regenerated table can never overwrite its own caption. Every one of them
has a generator; running it rewrites that file in place.

**Figures** are not in that position. Statuses below:

| status | meaning |
|---|---|
| **generated** | a script writes the file; re-running it reproduces what the draft carries |
| **panels** | a script builds each piece and the data behind it; the final figure is assembled in Keynote |
| **legacy** | revision-1 artifact from an untracked notebook; unchanged in revision 2 |

Run everything from the repository root with `--project=.`, or all at once:

```bash
bash reproduce/make_tables.sh
```

## Section 6.2 — parameter recovery (synthetic)

| float | status | how |
|---|---|---|
| `fig:recoverpoisson` (`figures/BothRecovery.pdf`) | **panels** → `figures/panels/recovery/` | `recovery/figures/export_panel_data.jl` then `make_panels.py` |
| `table:poisrecover` | **generated** → `tables/recovery_poisson.tex` | `summarize_recovery.jl` — commented out in the draft |
| `table:nbrecover` | **generated** → `tables/recovery_negbin.tex` | same command — commented out in the draft |

The grid behind all three:

```bash
julia --project=. analysis/synthetic/recovery/run_recovery_poisson.jl
julia --project=. analysis/synthetic/recovery/run_recovery_negbin.jl
julia --project=. analysis/synthetic/recovery/summarize_recovery.jl
```

Both drivers run locally in one process; they do not need the cluster.

## Section 6.3 and Appendix D — factor model (synthetic)

| float | status | how |
|---|---|---|
| `table:infofactor` (Table 1) | **generated** → `tables/factor_inforate.tex` | `make_tables.py --design B` |
| `fig:factordata` (`figures/factorsfig.pdf`) | **generated** | `analysis/synthetic/factor_model/figures/make_factorfig.py` |
| `table:factoress` (Table D.1) | **generated** → `tables/factor_diagnostics.tex` | `make_tables.py --design B --diag-layout tall` |
| `table:sparseprior` (Table D.3) | **generated** → `tables/sparse_prior.tex` | `make_sparse_table.py` |

```bash
python3 analysis/synthetic/factor_model/cluster/make_tables.py --design B --diag-layout tall
python3 analysis/synthetic/factor_model/sparse_priors/make_sparse_table.py
```

Inputs are the packed per-cell sweep `cluster/results_b.csv` (8000 cells) and `sparse_priors/results_b.csv` + `sparse/results_b_a1_closedform.csv` (1500 + 150 cells),
all tracked. The second sparse grid is **not** superseded: the a = 1 re-run landed on faster
nodes and `make_sparse_table.py` uses it as the hardware probe that corrects the two
wall-clock columns.

Each of those files is one sweep's per-cell CSVs concatenated by `reproduce/pack_results.py`
— 8000 single-row files per Section 6.3 sweep, which is the right shape for a restartable
SLURM array and the wrong shape for a clone. Both generators prefer the exploded directory
when it is present and fall back to the packed file, so they behave identically on a machine
that ran the sweep and on a fresh checkout. Verified: both produce byte-identical output
either way.

`make_factorfig.py` additionally needs `cluster/figsamples_b/` (65 MB of posterior samples)
and `gen/data/` (3000 simulated datasets, 12 MB); neither is tracked, so the Section 6.3
figure is the one item here a clone cannot rebuild. `gen/make_datasets.R` does ship and
regenerates the second. Every table above runs from a clone with no cluster access.

## Section 7.1 and Appendix E — flights

| float | status | how |
|---|---|---|
| `table:info_flight` (Table 2) | **generated** → `tables/flights_inforate.tex` | `julia --project=. analysis/flights/summarize_flights.jl` |
| `fig:flight_postpreds` (`figures/flights/flights_all_revision.pdf`) | **panels** → `figures/panels/flights/` | `flights/figures/export_panel_data.jl` then `make_panels.py` |
| `table:flightcompute` (Table E.1) | **generated** → `tables/flights_compute.tex` | same command |
| `table:info_flight_STAR` | — | commented out in the draft |

The held-out campaign that feeds it:

```bash
julia --project=. analysis/flights/runflights_heldout.jl <maskSeed> <chainSeed> <D> <type> <g>
```

over masks 101–105 and chains 1–4; see `analysis/flights/revision2/cluster/` for the
SLURM driver. Output lands in `output/flights/revisionsamples/`, which
`summarize_flights.jl` reads.

## Section 7.2 and Appendix E — COVID

| float | status | how |
|---|---|---|
| `COVID_forecast` (`figures/covid/forecast10legend_revision.pdf`) | **panels** → `figures/panels/covid_forecast/` | `compile_figdata.jl` then `covid/figures/make_forecast_panels.py` |
| `COVID_structure` (`figures/covid/structure_revision2.pdf`) | **panels** → `figures/panels/covid_structure/` | `compile_figdata.jl` then `covid/figures/make_structure_panels.py` |
| `table:COVIDinfo` (Table E.2) | **generated** → `tables/covid_inforate.tex` | `julia --project=. analysis/covid/summarize_covid.jl` |
| `table:COVIDprior` (Table E.3) | **generated** → `tables/covid_prior.tex` | `julia --project=. analysis/covid/make_prior_table.jl` — pairs two grids, so it is its own script |
| `table:COVIDdiag` (Table E.4) | **generated** → `tables/covid_diagnostics.tex` | `summarize_covid.jl` |

The revision-2 campaign is driven by `analysis/covid/revision2/cluster/run_diag_chain.jl`,
**not** by `analysis/covid/runcovid_heldout.jl`. The two write different key names and the
newer one evaluates the held-out likelihood inside the sweep loop and stores functionals
rather than whole states; `summarize_covid.jl` maps the names and reads the newer format.
`runcovid_heldout.jl` is kept for the revision-1 runs.

```bash
INFOGAINDIR=infogain      julia --project=. analysis/covid/summarize_covid.jl   # eps = 0.5
INFOGAINDIR=infogain_eps0 julia --project=. analysis/covid/summarize_covid.jl   # eps = 0
```

Figure inputs, once a grid is in `output/covid/<dir>/`:

```bash
julia --project=. analysis/covid/revision2/compile_figdata.jl output/covid/infogain_eps0 figdata/
julia --project=. analysis/covid/revision2/export_structure_csv.jl
```

## Sections 1, 3, 4 and Appendix A — illustrative figures

All **legacy**, unchanged since revision 1, each from an untracked notebook or `.Rmd`:

| figure | source |
|---|---|
| `figures/section1/figure1color.pdf` | `figures/figure1/figure1.ipynb` |
| `figures/section2/pmfbarsall_small.pdf` | `figures/section2/MaxPoissonHistograms.ipynb` |
| `figures/section2/fano_all_smaller.pdf` | `figures/section2/juliafano/fanofactor.ipynb`, `fanofactorlimits.Rmd` |
| `figures/section4NB/pmfbarsallNB_small.pdf` | `figures/section2/MaxNBHistograms.ipynb` |
| `figures/section4NB/fanoNB_small.pdf` | `figures/section2/juliafano/fanofactorNB.ipynb`, `negativebinomials.Rmd` |
| `figures/section2/remark_appendix.pdf` | `figures/section2/juliafano/remark1.ipynb` |
| `figures/hidden/hidden_lppd.pdf` | `figures/synthetic/hidden/hidden_lppd.ipynb` |
| `figures/birds/*`, `figures/genes/*` | `figures/birds/`, `figures/genes_polya/` notebooks |

`table:birds_lppd` is **legacy** too: `tables/birds_inforate.tex` is a static file carried
over from revision 1, the one table here with no generator.

## Figure panels

Four figures are composed in Keynote. Each panel in the paper was drawn by a notebook; the
work in progress is turning those notebooks into scripts, unchanged except that the input
is repointed from their ad-hoc `.jld` files to the campaign output a reviewer can
regenerate. Ported scripts write into `draft/figures/panels/<figure>/`.

| panel | source notebook | status |
|---|---|---|
| §6.2 Poisson intervals + $D$ histograms | `parameter_recovery_figure.ipynb` | **ported** — `recovery/figures/make_poisson_panels.jl` |
| §6.2 negative binomial intervals | `parameter_recovery_figure_nb.ipynb` | **ported** — `recovery/figures/make_negbin_panels.jl` |
| §7.1 (a) posterior predictives | `flightposteriorpredictive.ipynb` cell 6 | **ported** — `flights/figures/make_panel_a.jl` |
| §7.1 (b) mean $D_k$ by direction | `makeflightplot.ipynb` | **ported** — `flights/figures/{export_route_data.jl, make_panel_b.jl}` |
| §7.1 (c) LAS east/west map | `makeflightplot2.ipynb` | **ported** — `flights/figures/make_panel_c.py` |
| §7.2 structure, $\phi_{k,t}$ | `timecomponent.ipynb` | **ported** — `covid/figures/make_timecomponent.jl` |
| §7.2 structure, county maps | `countymaps.ipynb` | **ported** — `covid/figures/make_countymaps.py` |
| §7.2 forecast, nine counties | `forecast_panelD.ipynb` | **ported** — `covid/figures/make_forecast_panels.jl` |

**The forecast panel reads derived quantiles, not chains.** Its campaign is the eps = 0
information-gain grid, which lives on the cluster at
`/net/scratch/$USER/orderstats/infogain_eps0` — 30 cells x 4 chains, 123 GB. Rather than
copy that, run `compile_figdata.jl` there and fetch the three CSVs it writes (552 KB) into
`output/covid/figdata/`. Verified: the panels then match the published figure.

Two traps on that path. `compile_figdata.jl` used to glob `summary_chain<N>.jld`, but this
campaign only ever wrote `diag_chain<N>.jld` — the name `configs.sh`'s `outfile_for()`
uses — and the durable `summary_chain` copies do not exist anywhere on the cluster, so the
script silently matched nothing. It now accepts both. And it emits the 5-95% interval the
panels draw alongside the 2.5-97.5% the tables use, plus the county FIPS the history line
needs; it previously carried only the 95% pair.

The February `covid2gamma`/`covid4gamma` chains in `output/covid/revision_predictive/` are
an earlier pass. Building the panel from them puts the two arms' widths the wrong way
round, which is a silent failure once it is a PDF — do not use them.

`bash reproduce/make_figures.sh` runs what is ported. Six of the eight are Julia/Plots.jl
and two are Python/plotly; the Julia drawing scripts run under `analysis/figures_env`, a
second environment carrying Plots, StatsPlots, Colors and LaTeXStrings so the main
`Project.toml` that reviewers instantiate stays lean.

The Section 6.3 figure is not in this set — it already has an end-to-end generator,
`analysis/synthetic/factor_model/figures/make_factorfig.py`.

## What is deliberately not here

Each study accumulated diagnostic, validation and planning material — Geweke and Schein
joint-distribution tests, mode censuses, epsilon ladders, A/B probes, `PLAN` and `FINDINGS`
notes, the §6.2 follow-up scripts. None of it produces a table or figure and nothing in the
draft cites any of it, so it was moved out of `analysis/` into `tests/` and is not
tracked — see `tests/README.md`. What remains under `analysis/` is the campaign drivers,
the table and figure generators, and the data generation.

## Numbers in the running text

Tables and figures are covered above. These are the numbers that appear only in prose.
Design settings — sample sizes, priors, chain counts, `K`, `D_max` — are not listed: they
are constants at the top of the run scripts and are reproducible by reading them.

**Dataset statistics.** `julia --project=. analysis/data_summary.jl` recomputes every one
from `data/`, printing the draft's claim beside each so a mismatch is visible. It covers
the flights counts and dispersion indices (§7.1), the COVID matrix shape (§7.2), and the
genes and birds shapes, sparsity and dispersion (Appendix E). **Three do not currently
match** — see "Known gaps".

**Fit statistics.** Each comes from the study's summarizer:

| claim | section | source |
|---|---|---|
| predictive coverage 95.7% / width 35.7 min, against 98.1% / 45.1 min | §7.1 | `summarize_flights.jl`, "PREDICTIVE COVERAGE" block — **reproduces** 95.7% and 98.1% exactly; widths come out 36.1 and 45.3 |
| MedNB sits $0.009 \pm 0.001$ nats behind NB | §6.3 | `make_tables.py` (the paired statistic behind Table 1) |
| median $\widehat{R}$ 1.23 for $\mu_{i,t}$ against 1.04 | Appendix E | `summarize_covid.jl` → `tables/covid_diagnostics.tex` |
| information gain from the prior, 0.251 and 0.056 | Appendix E | `make_prior_table.jl` → `tables/covid_prior.tex` |
| compute time 2.5 min per 100 iterations | §7.2 | **no source** — see "Known gaps" |
| largest posterior probability of underdispersion ≈ 0.1 | Appendix E | **no source** — genes, revision-1 result |

## Known gaps

0. **Table D.3's a = 1 STAR-NN timings are on faster hardware than the rest of the row.**
   Those cells came from a re-run that landed on nodes ~1.14x quicker per core. The
   measurement is sound; it is not comparable with the five other concentrations beside
   it, and it inflates the collapse the table documents — slice reads 48.8x against 42.7x
   on matched hardware, MH 101x against 88x. `submit_sparse.sbatch` now pins
   `--constraint=a100`, so one re-run of the grid (1500 cells, ~9 core-hours) settles it.

1. **Two prose claims have no source at all.** §7.2's "2.5 minutes per 100 iterations" —
   `summarize_covid.jl` deliberately refuses to report timing, because the grid spans node
   classes and the spread between them exceeds the spread between arms, so this needs a
   dedicated pinned-hardware benchmark. And Appendix E's genes "largest posterior
   probability of underdispersion is only about 0.1", a revision-1 result.

2. **No script composes the four Keynote figures.** Every panel is now generated, but the
   final arrangement — panel letters, titles, relative sizes — is manual and always was.
   Re-running the panel scripts will not reproduce the published PDFs pixel for pixel.

3. **`tables/birds_inforate.tex` is static.** It is the one table with no generator —
   a revision-1 result, unchanged, carried over as a file so the draft is uniform.

4. **One table has no generator.** `tables/birds_inforate.tex` is a revision-1 result,
   unchanged, carried as a static file so the draft is uniform. Every other table in the
   paper is now generated from its real campaign and was checked against the transcribed
   version it replaced:

   | table | result |
   |---|---|
   | `factor_inforate`, `factor_diagnostics`, `sparse_prior` | byte-identical, from tracked packed results |
   | `flights_compute` | byte-identical |
   | `flights_inforate` | identical but for STAR's error bar: 2 SE is exactly 0.0025, a rounding tie (.002 generated, .003 published) |
   | `covid_inforate` | byte-identical |
   | `covid_prior` | byte-identical |
   | `covid_diagnostics` | one cell: ESS/s at $D_{i,t}=7$, 0.0039 against 0.0038 |

   Getting there turned up one real bug: `summarize_flights.jl` aggregated $\widehat{R}$ as
   the median over routes averaged over splits, which reads ~1.00 for every arm. Table
   E.1's caption says "maximized over routes and splits"; with that it reproduces exactly.
   Note that ESS and $\widehat{R}$ in that same row use *different* aggregations.

   **Running the COVID and flights generators needs the cluster.** Their grids are 123 GB
   and 629 MB respectively. The flights samples were fetched to
   `output/flights/revisionsamples.nosync/` (the suffix keeps them out of iCloud while
   staying under `output/`, so the draft-write guard still passes); the COVID tables were
   produced on the cluster and only the `.tex` files brought back. Both generators accept
   `diag_chain<N>.jld` as well as `summary_chain<N>.jld` — the campaigns only ever wrote
   the former, and without that they silently find no cells.

   A generator run on anything outside `output/` REFUSES to write `draft/tables/`. That
   guard exists because a fixture run of `summarize_flights.jl` during this work silently
   replaced Table 2 and Table E.1 with synthetic numbers, caught only by a timestamp check.

5. **The §6.2 grid has not been re-run since the port.** The numbers in the draft come
   from the original notebook session, which set no seed, so re-running gives different
   draws. The negative binomial half is pinned at $D = 5$, matching the samples the
   published figure was drawn from; the text said $D = 3$ until 3 November and was
   corrected to agree.

6. **Thirteen revision-1 figures depend on untracked notebooks.** They are unchanged and
   the rendered PDFs are in `draft/figures/`, but a reviewer cannot regenerate them.
