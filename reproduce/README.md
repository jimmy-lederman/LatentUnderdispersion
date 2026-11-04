# Reproducing the tables and figures

Start here if you want to check a number in the paper against the run that produced it.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # once
bash reproduce/make_tables.sh                          # every table in the paper
bash reproduce/make_figures.sh                         # the pieces of every Keynote figure
```

`make_tables.sh` runs each generator in turn, keeps going when one cannot run, and lists
what it skipped at the end. The usual reason for a skip is that the run output for that
campaign is not in `output/` — the flights and COVID grids are produced on a cluster.

Every table in the paper is one file in `draft/tables/`, holding the `tabular` environment
and nothing else; the float, caption and label live in the section that `\input`s it. A
generator rewrites only its own files there, so regenerating a table can never disturb its
caption. Pass `--no-draft` to the Python generators to print instead of writing.

## What is in here

| file | what it does |
|---|---|
| `MANIFEST.md` | every float in the draft, its generator, and its status. **Read this first.** |
| `make_tables.sh` | runs all table generators in sequence |
| `make_figures.sh` | builds the panels and panel data for the four hand-assembled figures |
| `pack_results.py` | concatenates a sweep's per-cell CSVs into the single packed file the repository ships |

Table generators live with the experiment that produces them, under `analysis/` and
`revision2_experiments/`; `MANIFEST.md` names each one.

## What is reproducible from a clone, with no cluster

* **Section 6.2**, parameter recovery — the whole grid. Two Julia scripts, run them in
  sequence (one Julia process at a time; two at once on one machine are much slower than
  twice one).
* **Section 6.3 and Appendix D**, the factor-model simulation study — all tables. The
  3200-cell sweeps ship packed as CSVs, so the generators read them directly. The sweeps
  themselves need a cluster; the tables do not.
* **Appendix D.3**, sparse priors — the table, from the tracked grid.

## What needs run output copied in first

* **Section 7.1**, flights — `output/flights/revisionsamples/`, 5 masks x 4 chains x 8
  model configurations (160 runs).
* **Section 7.2**, COVID — `output/covid/infogain_eps0/` for Tables E.2 and E.4,
  `output/covid/infogain/` for the eps = 0.5 robustness column, and
  `output/covid/infogain_iidphi/` for Table E.3.

Both campaigns are one script taking its knobs on the command line or from the
environment, with the paper's configuration as the default:

```bash
julia --project=. analysis/flights/runflights.jl <maskSeed> <chainSeed> <D> <type> <g>
julia --project=. analysis/covid/runcovid.jl <chainSeed>
```

A campaign is a loop over the grid each script documents in its header. The COVID sbatch
files under `cluster/covid/` schedule that loop and set the overrides
for the two non-default grids; the flights cluster harness is archived under
`cluster/flights/`.

## Figures

One figure has an end-to-end generator (Section 6.3's). The other four are composed in
Keynote: `make_figures.sh` builds their panels and the data behind each into
`draft/figures/panels/`, but the final arrangement is manual. See the "Figure panels"
section of `MANIFEST.md`.
