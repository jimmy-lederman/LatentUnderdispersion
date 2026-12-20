# Section 7.2 structure figure: the county maps. Needs geopandas and plotly 5.x.

import os
import warnings

import pandas as pd
import plotly.figure_factory as ff
import plotly.io as pio

warnings.filterwarnings("ignore")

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
