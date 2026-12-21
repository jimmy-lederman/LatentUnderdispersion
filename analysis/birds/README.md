# Appendix E.5 — Finnish bird abundance

| Script | Arguments | Model |
|---|---|---|
| `runbirds_fullD.jl` | `chainSeed D K Q` | MaxPois with a prior on `D`, full data |
| `runbirds_fullCov.jl` | `chainSeed D K` | MaxPois with the 21 site covariates entering `D` |
| `runbirds_heldoutD.jl` | `maskSeed chainSeed D K` | held-out evaluation |

The data is not distributed here. Drop `birds_final_counts.csv` and
`birds_final_covariates.csv` into `data/birds/` and the scripts run unchanged;
`data/birds/data_dictionary.txt` gives the file layout and where to get them.
