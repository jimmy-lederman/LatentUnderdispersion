# Appendix E.5 — Finnish bird abundance

The three scripts here reproduce the Appendix E.5 runs:

| Script | Arguments | Model |
|---|---|---|
| `runbirds_fullD.jl` | `chainSeed D K Q` | MaxPois with a prior on `D`, full data |
| `runbirds_fullCov.jl` | `chainSeed D K` | MaxPois with the 21 site covariates entering `D`, full data |
| `runbirds_heldoutD.jl` | `maskSeed chainSeed D K` | held-out evaluation |

## The data is not in this repository

All three read `data/birds/birds_final_counts.csv` (and `runbirds_fullCov.jl` also
reads `data/birds/birds_final_covariates.csv`), which are **not distributed here**.
The survey records belong to the Finnish national breeding bird monitoring
programme and we do not hold the right to republish them.

`data/birds/data_dictionary.txt` documents the file layout and gives three routes
to the data:

- the **CC0 Dryad deposit**, <https://doi.org/10.5061/dryad.bzkh189br>, which is
  openly reusable but has the survey-site coordinates coarsened;
- **`birds2.rds`** in <https://github.com/braden-scherting/barcode>, which holds
  the same 2826 × 132 bird count matrix and the same 2826 × 21 covariate matrix
  used here, with identical column ordering and identical counts;
- the **original uncoarsened data**, from the corresponding author of
  Piirainen et al. (2023) on reasonable request.

The matrix fit in Appendix E.5 has 137 columns: the 132 birds in `birds2.rds` plus
five mammal species recorded by the same transect scheme. See the data dictionary
for the exact columns. A reviewer rebuilding from `birds2.rds` alone will therefore
reproduce 132 of the 137 columns.

Drop the CSVs into `data/birds/` and the scripts run unchanged.
