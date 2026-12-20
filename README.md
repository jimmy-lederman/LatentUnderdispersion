# Modeling Latent Underdispersion with Discrete Order Statistics

Code and data for the paper, covering the data augmentation algorithm, both synthetic
experiments, and all four case studies.

## Repository Structure

```
├── analysis/       # Every experiment in the paper, one folder per study
│   ├── synthetic/      # Section 6 and Appendix D simulation studies
│   │   ├── recovery/       # 6.2  parameter recovery
│   │   ├── factor_model/   # 6.3, D.1-D.2  factor model
│   │   └── sparse_priors/  # D.3  sparse priors
│   ├── flights/        # 7.1, E.1
│   ├── covid/          # 7.2, E.2-E.4
│   ├── birds/          # E.5
│   └── genes/          # E.6
├── models/         # Model definitions
├── helper/         # Core sampling and data augmentation utilities
├── data/           # Datasets for the 4 case studies
├── reproduce/      # Which script produces which table or figure, and a driver that runs them
├── tests/          # Diagnostics and sampler validation (not tracked; nothing in the paper uses it)
└── draft/tables/   # One generated file per table (not tracked; the generators are)
```

Each case-study folder holds its run and summarize scripts at the top level, with the
revision-2 cluster campaign under `revision2/`.

**If you are checking a number in the paper, start at
[`reproduce/MANIFEST.md`](reproduce/MANIFEST.md).** It lists every table and figure in the
draft with the command that produces it, and is explicit about which pieces are generated
and which are arranged by hand.

## Getting Started

1. Install [Julia](https://julialang.org/) (developed with Julia 1.11).

2. Install dependencies:
   ```bash
   julia --project=. -e 'using Pkg; Pkg.instantiate()'
   ```

3. Regenerate every table in the paper:
   ```bash
   bash reproduce/make_tables.sh
   ```
   Each table is one file in `draft/tables/` holding the `tabular` and nothing else; the
   float, caption and label stay in the section that `\input`s it. Steps whose run output is
   not present are skipped and listed at the end — the Section 6.3 tables come out of a
   clone with no cluster access, the two case-study campaigns need their output copied into
   `output/` first.

4. Build the pieces of the hand-assembled figures:
   ```bash
   bash reproduce/make_figures.sh
   ```
   Four figures in the paper are composed in Keynote. This writes each panel, and the data
   behind it, to `draft/figures/panels/`; the arrangement itself stays manual.

5. Or run a single analysis script, e.g.:
   ```bash
   julia --project=. analysis/flights/runflights.jl 101 101 3 1 0
   ```

Output is saved to `output/`.

Run Julia jobs one at a time. Two concurrent chains on one machine are dramatically slower
than the same two in sequence.

## Synthetic Experiments

| Section | Experiment | Where |
|---|---|---|
| 6.2 | Parameter recovery for univariate Poisson and negative binomial order statistic models | `analysis/synthetic/recovery/` |
| 6.3, D.1–D.2 | Factor model simulation study: 4 data-generating processes x 8 models x 250 seeds (design C, the revision-2 staircase) | `analysis/synthetic/factor_model/` |
| D.3 | Cost of losing conjugacy under sparse priors | `analysis/synthetic/factor_model/sparse_priors/` |

See [`analysis/synthetic/README.md`](analysis/synthetic/README.md). Section 6.2 runs
locally. Section 6.3 is a SLURM campaign, but its per-cell results are tracked, so its
tables regenerate without a cluster.

## Data

Each subfolder in `data/` contains a `data_dictionary.txt` describing all files and columns.

| Folder | Case Study | Description |
|--------|-----------|-------------|
| `data/birds/` | Finnish bird abundance | 2826 survey sites × 137 species, with covariates |
| `data/covid/` | COVID-19 case counts | 3105 US counties × 296 days, cumulative counts |
| `data/flights/` | Frontier Airlines flights | 42773 flights with air time, distance, and airport metadata |
| `data/genes/` | RNA-seq gene expression | 1000 tissue samples × 309 genes from TCGA |

## Models

Each model is defined as a Julia struct extending the `MatrixMF` base class from
`helper/MatrixMF.jl`.

| Folder | Case Study | Description |
|--------|-----------|-------------|
| `models/birds/` | Birds | Poisson order statistic model with and without covariates |
| `models/covid/` | COVID-19 | `covid.jl`, the Section 7.2 model for cumulative counts. The revision-1 ablation variants produce no float in this draft and are archived under `covid_old/` |
| `models/flights/` | Flights | Air travel times: `flights.jl` (median-of-$D_k$ Poisson), `flights_NB.jl` (negative binomial parent, fixed $D$) and `flights_STAR.jl` (the STAR competitor). All three put a hierarchical prior on the route-level parameter |
| `models/genes/` | Genes | Negative binomial order statistic model for RNA-seq counts |
| `models/factormodels/` | Section 6.3, Appendix D | The simulation study's eight arms: `PoissonMF.jl` and `NegBinMF.jl`, their median-of-$D$ counterparts `OrderStatisticPoissonMF.jl` and `OrderStatisticNegBinMF.jl`, and the STAR baselines `STARMFG.jl` plus the non-negative `STARMFNN{,floor,sparse}.jl` added in revision 2 |
| `models/univariate/` | Section 6.2 | The parameter-recovery pair: `OrderStatisticPoissonUnivariate.jl` and `OrderStatisticNegBinUnivariate.jl`. There is no STAR arm in Section 6.2 |

## Helper Code

| File | Description |
|------|-------------|
| `helper/MatrixMF.jl` | Base class for all models; defines the MCMC sampling interface |
| `helper/OrderStatsSampling.jl` | Conditional order statistic sampling (Algorithm B from the paper) |
| `helper/PoissonOrderPMF.jl` | PMF computation for Poisson order statistics |
| `helper/NegBinPMF.jl` | PMF computation for negative binomial order statistics |

## Analysis Scripts

The code is split by what it does, not by which study it belongs to.

**`analysis/` PRODUCES run output.** One campaign script per study, each carrying the
paper's configuration as its own defaults, so a bare invocation reproduces a cell:

- `analysis/flights/runflights.jl` — Section 7.1, held-out evaluation
- `analysis/covid/runcovid.jl` — Section 7.2, one chain per invocation
- `analysis/synthetic/` — the Section 6 and Appendix D simulation studies
- `analysis/birds/`, `analysis/genes/` — full model runs

**`summary/` READS run output and writes a draft artifact** — every table generator and
figure-panel script, mirroring the same study layout, plus `summary/data_summary.jl` for
the statistics quoted in prose and `summary/figures_env/` for the plotting environment.
`reproduce/make_tables.sh` and `reproduce/make_figures.sh` drive it.

**`cluster/` schedules the runs** and is not tracked. It holds the SLURM harness for all
three campaigns — queue settings, node constraints, depot and quota workarounds for one
particular cluster. Nothing in it is needed to reproduce anything, because the campaign
scripts define the experiments themselves.

Run scripts take command-line arguments in a standard order:

- **Full-data scripts:** `chainSeed D K [Q]`
- **Held-out scripts:** `maskSeed chainSeed D K [Q] [type]`
- **Flights held-out:** `maskSeed chainSeed D type g`

`K` is the latent dimension for the mean. `Q` is the latent dimension for the order D.
`type` selects the model variant (see each script for details). `g` controls which
transformation to use for the STAR version (flights only).

### A note on the COVID case study

The whole campaign runs from `analysis/covid/runcovid.jl`, one chain per invocation. Its
defaults are the configuration of the reported grid, so `runcovid.jl <chainSeed>` needs no
environment at all; the other two grids (the eps = 0.5 robustness arm and the iid-phi
prior arm of Table E.3) are overrides, and its header lists them. Output lands in
`output/covid/infogain_eps0/D<D>_mask<seed>/`, which `summarize_covid.jl` reads.

It evaluates the held-out likelihood inside the sweep loop and stores functionals rather
than whole states, so it writes different key names from the revision-1 driver
(`runcovid_heldout.jl`, now archived under `analysis/covid/older_runcovid/` with the
ablation drivers). `summarize_covid.jl` maps both.
