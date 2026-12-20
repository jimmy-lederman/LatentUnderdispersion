# Modeling Latent Underdispersion with Discrete Order Statistics

Code and data for the paper: the data augmentation algorithm, both synthetic experiments,
and all four case studies.

## Repository Structure

```
├── analysis/       # Every experiment in the paper, one folder per study
│   ├── synthetic/
│   │   ├── recovery/                    # 6.2        parameter recovery
│   │   └── factor_model/                # 6.3, D.1-D.2  factor model
│   │       └── sparse_priors/           # D.3        sparse priors
│   ├── flights/        # 7.1, E.1
│   ├── covid/          # 7.2, E.2-E.4
│   ├── birds/          # E.5
│   └── genes/          # E.6
├── models/         # Model definitions
├── helper/         # Core sampling and data augmentation utilities
├── data/           # Datasets for the 4 case studies
└── summary/        # Reads run output and writes the tables and figure panels
```

The split is by what the code does: **`analysis/` produces run output, `summary/` reads it
and writes a draft artifact.** `summary/make_tables.sh` and `summary/make_figures.sh` drive
the second half. Generated tables and figures land in `draft/`, which is not tracked here.

## Getting Started

1. Install [Julia](https://julialang.org/) (developed with Julia 1.11).

2. Install dependencies:
   ```bash
   julia --project=. -e 'using Pkg; Pkg.instantiate()'
   ```

3. Regenerate every table in the paper:
   ```bash
   bash summary/make_tables.sh
   ```
   Each table is one file in `draft/tables/` holding the `tabular` and nothing else; the
   float, caption and label stay in the section that `\input`s it. Steps whose run output is
   not present are skipped and listed at the end. The Section 6.3 tables come out of a clone
   with no cluster access; the two case-study campaigns need their output copied into
   `output/` first.

4. Build the figures:
   ```bash
   bash summary/make_figures.sh
   ```
   Figures 7 and 8 are generated end to end. The other four are composed in Keynote; this
   writes each panel, and the data behind it, to `draft/figures/panels/`.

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
| 6.3, D.1–D.2 | Factor model simulation study: 4 data-generating processes x 8 models x 250 seeds | `analysis/synthetic/factor_model/` |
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

Each model is a Julia struct extending the `MatrixMF` base type from `helper/MatrixMF.jl`.

| Folder | Case Study | Files |
|--------|-----------|-------------|
| `models/birds/` | Birds (E.5) | `birds_final_nocovariates.jl` and `birds_final_covariate.jl`, the Poisson order statistic model without and with covariates, plus `MaxPoissonMF.jl` for the fixed `D > 1` arm |
| `models/covid/` | COVID-19 (7.2) | `covid.jl` |
| `models/flights/` | Flights (7.1) | `flights.jl` (median-of-$D_k$ Poisson), `flights_NB.jl` (negative binomial parent, fixed $D$) and `flights_STAR.jl` (the STAR competitor). All three put a hierarchical prior on the route-level parameter |
| `models/genes/` | Genes (E.6) | `genes_final.jl`, the negative binomial order statistic model, and `genes_base_final.jl`, the baseline without the order statistic |
| `models/factormodels/` | 6.3, Appendix D | Six files giving the simulation study's eight arms: `PoissonMF.jl`, `NegBinMF.jl`, their median-of-$D$ counterparts `OrderStatisticPoissonMF.jl` and `OrderStatisticNegBinMF.jl`, and the STAR baselines `STARMFG.jl` (Gaussian factor priors) and `STARMFNN.jl` (non-negative, added in revision 2). The STAR files each supply two arms, under the identity and square-root transformations |
| `models/univariate/` | 6.2 | `OrderStatisticPoissonUnivariate.jl` and `OrderStatisticNegBinUnivariate.jl`. There is no STAR arm in Section 6.2 |

## Helper Code

| File | Description |
|------|-------------|
| `helper/MatrixMF.jl` | Base type for all models; defines the MCMC sampling interface |
| `helper/OrderStatsSampling.jl` | Conditional order statistic sampling (Algorithm B from the paper) |
| `helper/PoissonOrderPMF.jl` | PMF computation for Poisson order statistics |
| `helper/NegBinPMF.jl` | PMF computation for negative binomial order statistics |
| `helper/mcmc_stuff.jl` | ESS and split-$\hat{R}$, used by the synthetic experiment drivers |

## Analysis Scripts

**`analysis/` produces run output.** One campaign script per study, each carrying the
paper's configuration as its own defaults, so a bare invocation reproduces a cell:

- `analysis/flights/runflights.jl` — Section 7.1, held-out evaluation
- `analysis/covid/runcovid.jl` — Section 7.2, one chain per invocation
- `analysis/synthetic/` — the Section 6 and Appendix D simulation studies
- `analysis/birds/`, `analysis/genes/` — full model runs

**`summary/` reads run output and writes a draft artifact** — every table generator and
figure script, mirroring the same study layout, plus `summary/figures_env/` for the
plotting environment.

Run scripts take command-line arguments in a standard order:

- **Full-data scripts:** `chainSeed D K [Q]`
- **Held-out scripts:** `maskSeed chainSeed D K [Q] [type]`
- **Flights held-out:** `maskSeed chainSeed D type g`

`K` is the latent dimension for the mean. `Q` is the latent dimension for the order `D`.
`type` selects the model variant (see each script for details). `g` controls which
transformation to use for the STAR version (flights only).

The SLURM harness that scheduled the published runs is not included. It holds queue
settings, node constraints and workarounds specific to one cluster, and nothing in it is
needed to reproduce anything: each campaign script defines its own experiment.

### A note on the COVID case study

The whole campaign runs from `analysis/covid/runcovid.jl`, one chain per invocation. Its
defaults are the configuration of the reported grid, so `runcovid.jl <chainSeed>` needs no
environment at all; the other two grids (the eps = 0.5 robustness arm and the iid-phi
prior arm of Table E.3) are environment-variable overrides, and its header lists them.
Output lands in `output/covid/infogain_eps0/D<D>_mask<seed>/`, which `summarize_covid.jl`
reads.

It evaluates the held-out likelihood inside the sweep loop and stores functionals rather
than whole states, so it writes different key names from the revision-1 driver.
`summarize_covid.jl` maps both.
