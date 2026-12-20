#!/usr/bin/env bash
# Build the pieces of the hand-assembled figures.
#
#   bash reproduce/make_figures.sh
#
# Four figures in the draft are composed in Keynote from panel PDFs. Each panel script here
# is a PORT of the notebook that actually produced that panel -- same library, same plot
# call, same styling -- with the input repointed from the notebook's ad-hoc .jld files to
# the campaign output a reviewer can regenerate. Panels land in
# draft/figures/panels/<figure>/.
#
# The drawing scripts run under summary/figures_env, a second Julia environment holding
# Plots/StatsPlots/Colors/LaTeXStrings. The data exporters run under the main one. Set the
# figures environment up once:
#
#   julia --project=summary/figures_env -e 'using Pkg; Pkg.instantiate()'
#
# All sample inputs live under output/, by study: output/<study>/<campaign>/. Each script
# takes its directory as an argument or an environment variable, so a different grid can be
# drawn without moving anything. Which campaign feeds which panel is in reproduce/MANIFEST.md.
#
# PORTED SO FAR
#   Section 7.1 (b)  posterior mean of D_k by direction   <- makeflightplot.ipynb
#   Section 7.1 (c)  LAS east/west map                    <- makeflightplot2.ipynb
#   Section 7.2      structure, phi_{k,t} panels          <- timecomponent.ipynb
#   Section 7.2      structure, county maps               <- countymaps.ipynb
#
#   Section 7.1 (a)  posterior predictives, three routes  <- flightposteriorpredictive.ipynb
#   Section 6.2      Poisson intervals + D histograms     <- parameter_recovery_figure.ipynb
#   Section 6.2      negative binomial intervals          <- parameter_recovery_figure_nb.ipynb
#   Section 7.2      forecast panels  <- forecast_panelD.ipynb, from the eps = 0 campaign's
#                    derived CSVs in output/covid/figdata/ (see that script's header)
#
# The county maps need geopandas and plotly 5.x, which the main python does not have; set
# STRUCTPY to an interpreter that does (on this machine, the `structure` conda env).
set -uo pipefail

cd "$(dirname "$0")/.."
PANELS=draft/figures/panels
FIGENV=summary/figures_env
FAILED=()

step() {
  local title="$1"; shift
  echo
  echo "=============================================================="
  echo " $title"
  echo "=============================================================="
  if ! "$@"; then
    echo ">> FAILED: $title"
    FAILED+=("$title")
  fi
}

STRUCTPY="${STRUCTPY:-/opt/anaconda3/envs/structure/bin/python}"

step "Section 6.2 panels  [parameter recovery]" \
  bash -c "julia --project=$FIGENV summary/synthetic/recovery/figures/make_poisson_panels.jl &&
           julia --project=$FIGENV summary/synthetic/recovery/figures/make_negbin_panels.jl"

step "Section 7.1 panel (a)  [posterior predictives]" \
  julia --project=$FIGENV summary/flights/figures/make_panel_a.jl

step "Section 7.1 panels (b) and (c)  [flights]" \
  bash -c "julia --project=. summary/flights/figures/export_route_data.jl '$PANELS/flights' &&
           julia --project=$FIGENV summary/flights/figures/make_panel_b.jl '$PANELS/flights' &&
           python3 summary/flights/figures/make_panel_c.py '$PANELS/flights'"

step "Section 7.2 forecast panels" \
  julia --project=$FIGENV summary/covid/figures/make_forecast_panels.jl

step "Section 7.2 structure, phi panels" \
  julia --project=$FIGENV summary/covid/figures/make_timecomponent.jl

if [ -x "$STRUCTPY" ]; then
  step "Section 7.2 structure, county maps" "$STRUCTPY" summary/covid/figures/make_countymaps.py
else
  echo
  echo "skipped: county maps need geopandas + plotly 5.x; set STRUCTPY to such an interpreter"
fi

echo
echo "=============================================================="
if [ ${#FAILED[@]} -eq 0 ]; then
  echo " all steps completed"
else
  echo " ${#FAILED[@]} step(s) did not complete:"
  for f in "${FAILED[@]}"; do echo "   - $f"; done
  echo
  echo " The usual cause is missing run output: the flights campaign is produced on the"
  echo " cluster and has to be copied into output/flights/revisionsamples/ first."
fi
echo "=============================================================="
echo "Panels are in $PANELS/. Assemble in Keynote; see reproduce/MANIFEST.md."
