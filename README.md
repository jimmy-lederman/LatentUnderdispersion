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
   julia --project=. analysis/flights/runflights_heldout.jl 101 101 3 1 0
   ```

Output is saved to `output/`.

Run Julia jobs one at a time. Two concurrent chains on one machine are dramatically slower
than the same two in sequence.

## Synthetic Experiments

| Section | Experiment | Where |
|---|---|---|
| 6.2 | Parameter recovery for univariate Poisson and negative binomial order statistic models | `analysis/synthetic/recovery/` |
| 6.3, D.1–D.2 | Factor model simulation study: 4 data-generating processes x 8 models x 100 seeds | `analysis/synthetic/factor_model/` |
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
| `models/covid/` | COVID-19 | Poisson order statistic model for cumulative counts; includes `ablation/` subfolder with ablation study variants |
| `models/flights/` | Flights | Air travel times: `flights.jl` (median-of-$D_k$ Poisson), `flights_NB.jl` (negative binomial parent, fixed $D$) and `flights_STAR.jl` (the STAR competitor). All three put a hierarchical prior on the route-level parameter |
| `models/genes/` | Genes | Negative binomial order statistic model for RNA-seq counts |
| `models/other_models/` | Sections 6.2, 6.3 | Univariate order statistic models and the Poisson / NB factorization baselines |
| `models/STARmodels/` | Section 6.3 | STAR baselines, including the non-negative variants added in revision 2 |

## Helper Code

| File | Description |
|------|-------------|
| `helper/MatrixMF.jl` | Base class for all models; defines the MCMC sampling interface |
| `helper/OrderStatsSampling.jl` | Conditional order statistic sampling (Algorithm B from the paper) |
| `helper/PoissonOrderPMF.jl` | PMF computation for Poisson order statistics |
| `helper/NegBinPMF.jl` | PMF computation for negative binomial order statistics |

## Analysis Scripts

Scripts in `analysis/` run the models and summarize their output:

- `analysis/synthetic/` — the Section 6 and Appendix D simulation studies
- `analysis/birds/` — full model run (covariates and no covariates), held-out evaluation (no covariates)
- `analysis/covid/` — full model run, held-out evaluation, and `summarize_covid.jl` for the Section 7.2 and Appendix E tables
- `analysis/flights/` — held-out evaluation and `summarize_flights.jl` for the Section 7.1 and Appendix E tables
- `analysis/genes/` — full model run

Run scripts take command-line arguments in a standard order:

- **Full-data scripts:** `chainSeed D K [Q]`
- **Held-out scripts:** `maskSeed chainSeed D K [Q] [type]`
- **Flights held-out:** `maskSeed chainSeed D type g`

`K` is the latent dimension for the mean. `Q` is the latent dimension for the order D.
`type` selects the model variant (see each script for details). `g` controls which
transformation to use for the STAR version (flights only).

### A note on the COVID case study

The revision-2 held-out campaign is driven by
`analysis/covid/revision2/cluster/run_diag_chain.jl`, not by
`analysis/covid/runcovid_heldout.jl`. The newer driver evaluates the held-out likelihood
inside the sweep loop and stores functionals rather than whole states, so its output has
different key names; `summarize_covid.jl` reads that format. `runcovid_heldout.jl` is kept
for the revision-1 runs.
