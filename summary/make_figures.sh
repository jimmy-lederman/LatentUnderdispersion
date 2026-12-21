#!/usr/bin/env bash
# Build the paper's figures.
#
#   bash summary/make_figures.sh
#
# Figures 7 and 8 are generated end to end into draft/figures/. The other four
# are assembled by hand in Keynote; this writes their panels, and the data
# behind each panel, to draft/figures/panels/<figure>/.
#
# Drawing scripts run under summary/figures_env; data exporters run under the
# main project. Set the figure environment up once:
#
#   julia --project=summary/figures_env -e 'using Pkg; Pkg.instantiate()'
#
# Inputs live under output/<study>/<campaign>/. Each script takes its directory
# as an argument or an environment variable.
#
# A step that fails does not stop the rest; failures are listed at the end. The
# usual cause is run output that is not on this machine.
set -uo pipefail

cd "$(dirname "$0")/.."
PANELS=draft/figures/panels
FIGENV=summary/figures_env
FACTORFIGS=summary/synthetic/factor_model/figures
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

# The county maps need geopandas and plotly 5.x. Prefer $STRUCTPY, else any
# python3 that can import both.
find_structpy() {
  local cand
  for cand in "${STRUCTPY:-}" python3; do
    [ -n "$cand" ] || continue
    command -v "$cand" >/dev/null 2>&1 || continue
    if "$cand" -c 'import geopandas, plotly' >/dev/null 2>&1; then
      echo "$cand"; return 0
    fi
  done
  return 1
}

step "Figure 7  [Section 6.3 information rate]" \
  python3 "$FACTORFIGS/make_inforate_fig.py"

# Seed 101 and CLIP=1.15 are what the published panel was drawn with.
step "Figure 8  [Section 6.3 factor loadings, seed 101]" \
  env CLIP=1.15 python3 "$FACTORFIGS/make_factorfig.py" 101

# The same panel for the three DGPs Figure 8 leaves out, stacked one per row.
step "Figure D.2  [Section 6.3 factor loadings, other three DGPs]" \
  env CLIP=1.15 python3 "$FACTORFIGS/make_factorfig_appendix.py" 101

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

if STRUCTPY_BIN=$(find_structpy); then
  step "Section 7.2 structure, county maps" "$STRUCTPY_BIN" summary/covid/figures/make_countymaps.py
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
  echo " The usual cause is missing run output. The flights and COVID grids are"
  echo " produced on the cluster and have to be copied into output/ first;"
  echo " Figure 8 needs the sample files under output/synthetic/factor_model/."
fi
echo "=============================================================="
echo "Figures 7 and 8 are in draft/figures/; panels are in $PANELS/."
