# Regenerate the Section 7.2 structure figure's county maps from the eps = 0 grid.
#
# This is the map cell of countymaps.ipynb, turned into a script and run over the three factors
# the caption describes instead of by hand-editing x1 -> x2 -> x3 between runs.
#
# The binning had to change, and for a substantive reason rather than a cosmetic one. theta is
# on the simplex here (each factor's county loadings sum to 1), so the raw values run from about
# 2e-5 to 0.19 and the notebook's binning_endpoints=[.1, 1, 10, 100] would drop essentially every
# county into the lowest bin. Worse, raw simplex loadings make the three maps mutually
# incomparable: every column sums to 1 regardless of how much of the epidemic that factor
# actually carries.
#
# So each factor's loadings are multiplied by that factor's peak phi. Since
# mu_{i,t} = Y_{i,t-1} + sum_k theta_{i,k} phi_{k,t}, the plotted quantity
#
#     theta_{i,k} * max_t phi_{k,t}
#
# is county i's expected contribution from factor k, in cases per day, at that factor's peak.
# That is directly interpretable, it is comparable across the three maps, and it lands in a range
# where endpoints [1, 10, 100, 1000] give the same five-class spread the original [.1, 1, 10, 100]
# gave -- one decade over, because the national scale now sits in phi rather than theta.
#
# Needs the `structure` conda env (geopandas + the plotly 5.x figure_factory):
#   /opt/anaconda3/envs/structure/bin/python figures/covid/structure/make_countymaps.py

import os
import warnings

import pandas as pd
import plotly.figure_factory as ff
import plotly.io as pio

warnings.filterwarnings("ignore")

# Kaleido stamps a "Loading [MathJax]/extensions/MathMenu.js" box into the corner of every
# PDF it writes unless MathJax is disabled. Nothing here renders TeX, so turn it off --
# otherwise the artifact rides into the Keynote slide.
try:
    pio.kaleido.scope.mathjax = None
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
# The sample inputs now live under output/, with every other run output, rather than
# beside this script. STRUCTDIR still overrides.
INDIR = os.environ.get("STRUCTDIR", os.path.join(
    HERE, "..", "..", "..", "output", "covid", "structure", "full_samples_eps0"))
SUFFIX = os.environ.get("MAPSUFFIX", "_eps0")

# county loadings, and the time curves they are scaled by. UFILE/VFILE let a different
# run be mapped without copying the script: the K=3 K-grid run writes revision_U_NK.csv
# and revision_V_KM.csv, the published eps=0 grid wrote the *5D.csv pair.
df2 = pd.read_csv(os.path.join(INDIR, os.environ.get("UFILE", "revision_U_NK5D.csv")))
V_KM = pd.read_csv(os.path.join(INDIR, os.environ.get("VFILE", "revision_V_KM5D.csv"))).to_numpy()

# county labels from the data matrix; row 0 is the day-of-week header row, as in the notebook
dftrue = pd.read_csv(os.path.join(HERE, "..", "..", "..", "figures", "covid",
                                  "structure", "usafull2.csv"))
fips = dftrue["x2"][1:]
assert len(fips) == len(df2), (len(fips), len(df2))

blues9 = [
    "rgb(198,219,239)",
    "rgb(158,202,225)",
    "rgb(107,174,214)",
    "rgb(33,113,181)",
    "rgb(8,48,107)",
]

# spring, summer, late-autumn -- peaks 1, 2 and 4 of five, matching the time panels. At any
# other K there is no such hand-picked list, so map every factor in peak-date order, which
# is the order make_timecomponent.jl lays the time panels out in. KLIST overrides either way.
K = V_KM.shape[0]
if "KLIST" in os.environ:
    KLIST = [int(x) for x in os.environ["KLIST"].split(",")]
elif K == 5:
    KLIST = [1, 2, 4]
else:
    KLIST = sorted(range(1, K + 1), key=lambda k: int(V_KM[k - 1].argmax()))
bins = [1, 10, 100, 1000]

for n, k in enumerate(KLIST, start=1):
    peak = float(V_KM[k - 1].max())
    values = df2[f"x{k}"] * peak
    print(f"k={k}: peak phi {peak:.4g}, plotted values "
          f"{values.min():.3g} .. {values.max():.3g}, "
          f"{int((values > bins[-1]).sum())} counties above {bins[-1]}")

    fig = ff.create_choropleth(
        fips=fips,
        values=values,
        county_outline={"color": "rgba(0,0,0,0)", "width": 0},
        state_outline={"color": "rgba(0,0,0,0)", "width": 0},
        binning_endpoints=bins,
        colorscale=blues9,
    )
    fig.layout.template = None
    fig.update_layout(legend_title_text=r"")

    # Panels go to draft/figures/panels/, with the other pieces that get assembled.
    outdir = os.environ.get("PANELDIR", os.path.join(
        HERE, "..", "..", "..", "draft", "figures", "panels", "covid_structure"))
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"map_k{n}{SUFFIX}.pdf")
    fig.write_image(out)
    print(f"  wrote {os.path.relpath(out, os.path.join(HERE, '..', '..', '..'))}")
