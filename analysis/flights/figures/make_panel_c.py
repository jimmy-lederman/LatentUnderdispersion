#!/usr/bin/env python3
"""Panel (c) of the Section 7.1 figure: east/west asymmetry on routes to and from LAS.

  python3 analysis/flights/figures/make_panel_c.py [paneldir]

Port of figures/flights/structure/Dstructure/makeflightplot2.ipynb, the cell that wrote
LASdiffrevision.pdf. The map is the notebook's: Scattergeo over an albers-usa projection
with grey land and state borders, black dots at the airports that fly the route, one line
per route coloured by the difference in mean D_k, and a seismic_r colourbar centred at
zero. Only the input path changed -- routesdf.csv now comes from export_route_data.jl.

LAS is airport 47 in data/flights/airportdata.csv, which is the index the notebook
hard-coded. It is looked up by code here so a change to the airport table cannot silently
re-point the panel at a different city.

meanD_diff = (mean D on X -> LAS) - (mean D on LAS -> X), so a positive value, blue on this
colour scale, means the EASTBOUND leg into LAS is the more concentrated one.

Reads  <paneldir>/routesdf.csv   (default draft/figures/panels/flights/)
Writes <paneldir>/panel_c_LASdiff.pdf
"""
import math
import os
import sys

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "draft", "figures", "panels", "flights")

src = os.path.join(DIR, "routesdf.csv")
if not os.path.isfile(src):
    sys.exit(f"missing {src} -- run analysis/flights/figures/export_route_data.jl first")
routes = pd.read_csv(src)
airports = pd.read_csv(os.path.join(ROOT, "data", "flights", "airportdata.csv"))

las = int(airports.index[airports.local_code == "LAS"][0]) + 1   # 1-based, as in the data
if las != 47:
    print(f"note: LAS is airport {las}, not the 47 the notebook hard-coded")

# --- the notebook's cell 2, with the hard-coded 47 replaced by the looked-up index
subset = routes[routes["destnum"] == las].copy()
lookup = routes.set_index(["destnum", "originnum"])["Dmean"]
subset["other_meanD"] = subset["originnum"].map(lambda o: lookup.get((o, las), float("nan")))
subset["meanD_diff"] = subset["other_meanD"] - subset["Dmean"]
result = subset[["destnum", "originnum", "meanD_diff", "originlon", "destlon",
                 "originlat", "destlat"]].dropna(subset=["meanD_diff"]).reset_index(drop=True)
filtered_df = airports[airports["lats"].isin(result["originlat"])]

# --- the notebook's cell 4
fig = go.Figure(data=go.Scattergeo(
    lon=filtered_df["lons"], lat=filtered_df["lats"],
    mode="markers", showlegend=False, marker_color="black"))
fig.update_layout(
    title="",                       # the paper's title is set in Keynote
    geo=dict(scope="usa", projection_type="albers usa", showland=True,
             landcolor="rgb(100, 100, 100)", showcountries=False,
             showsubunits=True, subunitcolor="rgb(50, 50, 50)", subunitwidth=1))

vmin = math.floor(result["meanD_diff"].min())
vmax = math.ceil(result["meanD_diff"].max())
norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
cmap = plt.cm.seismic_r
colors = [mcolors.to_hex(cmap(norm(v))) for v in result["meanD_diff"]]

for r in range(result.shape[0]):
    fig.add_trace(go.Scattergeo(
        lon=[result["originlon"][r], result["destlon"][r]],
        lat=[result["originlat"][r], result["destlat"][r]],
        mode="lines", line=dict(width=1.75, color=colors[r]),
        showlegend=False, name=str(result["meanD_diff"][r]),
        marker=dict(size=10, symbol="arrow-bar-up", angleref="previous")))

n_colors = 256
colorscale = [((v - vmin) / (vmax - vmin), mcolors.to_hex(cmap(norm(v))))
              for v in np.linspace(vmin, vmax, n_colors)]
fig.add_trace(go.Scattergeo(
    lon=[None], lat=[None], mode="markers",
    marker=dict(size=0, color=result["meanD_diff"], colorscale=colorscale,
                cmin=vmin, cmax=vmax,
                colorbar=dict(title="", ticks="outside", tickfont=dict(size=24)),
                showscale=True),
    showlegend=False))

out = os.path.join(DIR, "panel_c_LASdiff.pdf")
fig.write_image(out)
result.to_csv(os.path.join(DIR, "panel_c_data.csv"), index=False)
print(f"-> {os.path.relpath(out, ROOT)}")
print(f"   {len(result)} routes flown both ways with LAS; "
      f"meanD_diff in [{result['meanD_diff'].min():.2f}, {result['meanD_diff'].max():.2f}]")
