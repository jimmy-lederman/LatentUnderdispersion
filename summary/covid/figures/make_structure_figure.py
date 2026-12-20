# The Section 7.2 structure figure (COVID_structure), assembled end to end.
#
#   python3 summary/covid/figures/make_structure_figure.py
#
# This used to be figures/covid/structure/structure.key: the phi strip and the three county
# maps were dropped onto a Keynote slide, which then supplied the k=1/2/3 titles, the
# phi/theta row labels, one shared colour legend and the two wave annotations. All of that
# furniture is drawn here instead, so the figure the draft includes is reproducible from
# the panels without opening Keynote.
#
# The pieces come from the two panel scripts, and both must have been run at the suffix
# asked for here (default _k3):
#   STRUCTDIR=$PWD/output/covid/figdata_k3_dinit VFILE=revision_V_KM.csv KLIST=3,2,1 \
#       julia --project=summary/figures_env summary/covid/figures/make_timecomponent.jl
#   STRUCTDIR=$PWD/output/covid/figdata_k3_dinit UFILE=revision_U_NK.csv \
#       VFILE=revision_V_KM.csv KLIST=3,2,1 MAPSUFFIX=_k3 \
#       /opt/anaconda3/envs/structure/bin/python summary/covid/figures/make_countymaps.py
#
# Everything is placed as vector XObjects (show_pdf_page), so nothing is rasterised and the
# text in the panels stays selectable.

import os
import tempfile

import fitz

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

SUFFIX = os.environ.get("MAPSUFFIX", "_k3")
PANELDIR = os.environ.get(
    "PANELDIR", os.path.join(ROOT, "draft", "figures", "panels", "covid_structure"))
OUT = os.environ.get(
    "OUT", os.path.join(ROOT, "draft", "figures", "covid", "structure_revision2k3.pdf"))
ARROWS = os.environ.get("ARROWS", "1") != "0"

# The phi strip is a Plots 1x3 grid. These are its three y-axis lines and the plot width,
# in points of that PDF, measured off the rendered panel rather than assumed: the axes sit
# at a fixed pitch so one offset plus the pitch places all three columns.
AXIS_X, PITCH, PLOTW = 162.6, 466.1, 429.0
PLOT_TOP, PLOT_BOT = 5.0, 172.0        # plot area within the strip, same units

LEFT = 140.0                            # reserved for the row labels and the legend
TITLEH = 42.0                           # headroom above the strip for the k = n titles
GAP = 8.0                               # strip to map row
LABELH = 44.0                           # height of the phi / theta row labels


def ink_bbox(page, x_lo_frac=0.0, x_hi_frac=1.0, thresh=248):
    """Bounding box of non-white pixels within a horizontal slice, in page points."""
    pm = page.get_pixmap(dpi=72, colorspace=fitz.csGRAY)
    w, h = pm.width, pm.height
    data = pm.samples
    x_lo, x_hi = int(w * x_lo_frac), int(w * x_hi_frac)
    xs0, ys0, xs1, ys1 = w, h, -1, -1
    for y in range(h):
        row = data[y * pm.stride: y * pm.stride + w]
        for x in range(x_lo, x_hi):
            if row[x] < thresh:
                if x < xs0: xs0 = x
                if x > xs1: xs1 = x
                if y < ys0: ys0 = y
                if y > ys1: ys1 = y
    if xs1 < 0:
        raise RuntimeError("no ink found in slice")
    sx, sy = page.rect.width / w, page.rect.height / h
    return fitz.Rect(xs0 * sx, ys0 * sy, (xs1 + 1) * sx, (ys1 + 1) * sy)


def mathpdf(expr, tmpdir):
    """Render one mathtext expression to a tight, transparent single-page PDF."""
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(2.0, 1.0))
    fig.text(0.5, 0.5, expr, ha="center", va="center", fontsize=40)
    path = os.path.join(tmpdir, "lab%d.pdf" % abs(hash(expr)))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01, transparent=True)
    plt.close(fig)
    return fitz.open(path)


def main():
    phi_path = os.path.join(PANELDIR, f"phi_panels{SUFFIX}.pdf")
    map_paths = [os.path.join(PANELDIR, f"map_k{n}{SUFFIX}.pdf") for n in (1, 2, 3)]
    for p in [phi_path] + map_paths:
        if not os.path.isfile(p):
            raise SystemExit(f"missing {p}\nRun the two panel scripts first (see header).")

    phi = fitz.open(phi_path)
    maps = [fitz.open(p) for p in map_paths]

    # Each plotly map carries its own legend on the right. Crop it off all three and reuse
    # one copy of it as the figure's shared legend, which is what the slide did.
    map_box = ink_bbox(maps[0][0], 0.0, 0.82)
    leg_box = ink_bbox(maps[0][0], 0.82, 1.0)
    map_h = PLOTW * map_box.height / map_box.width

    W = LEFT + phi[0].rect.width + 10.0
    H = TITLEH + phi[0].rect.height + GAP + map_h

    doc = fitz.open()
    page = doc.new_page(width=W, height=H)

    page.show_pdf_page(fitz.Rect(LEFT, TITLEH, LEFT + phi[0].rect.width,
                                 TITLEH + phi[0].rect.height), phi, 0)

    centers = [LEFT + AXIS_X + k * PITCH + PLOTW / 2 for k in range(3)]
    map_top = TITLEH + phi[0].rect.height + GAP
    for c, m in zip(centers, maps):
        page.show_pdf_page(fitz.Rect(c - PLOTW / 2, map_top, c + PLOTW / 2, map_top + map_h),
                           m, 0, clip=map_box)

    # shared legend, scaled to the left margin and stacked under the theta label
    leg_w = LEFT - 16.0
    leg_h = leg_w * leg_box.height / leg_box.width
    leg_y = map_top + LABELH + 16.0
    page.show_pdf_page(fitz.Rect(8.0, leg_y, 8.0 + leg_w, leg_y + leg_h),
                       maps[0], 0, clip=leg_box)

    for k, c in enumerate(centers, start=1):
        t = f"k={k}"
        page.insert_text((c - fitz.get_text_length(t, fontname="helv", fontsize=26) / 2,
                          TITLEH - 10), t, fontname="helv", fontsize=26)

    # Row labels. insert_text has no math mode and the base-14 fonts have no phi or theta
    # in WinAnsi -- both come out as a stray dot -- so each label is rendered once through
    # matplotlib's mathtext into a tight vector PDF and placed like the other pieces.
    with tempfile.TemporaryDirectory() as tmp:
        for expr, top in (("$\\phi_{k,t}$", TITLEH + (PLOT_TOP + PLOT_BOT) / 2 - LABELH / 2),
                          ("$\\theta_{i,k}$", map_top + 6.0)):
            lab = mathpdf(expr, tmp)
            w = LABELH * lab[0].rect.width / lab[0].rect.height
            page.show_pdf_page(fitz.Rect(16.0, top, 16.0 + w, top + LABELH), lab, 0)
            lab.close()

    if ARROWS:
        # The two annotations the slide carried, aimed at the peaks they name. Fractions are
        # of each panel's plot rect, so they follow the panels if the geometry changes.
        def arrow(panel, fx, fy, text, tx, ty, align="left"):
            x0 = LEFT + AXIS_X + panel * PITCH
            tip = fitz.Point(x0 + fx * PLOTW, TITLEH + PLOT_TOP + fy * (PLOT_BOT - PLOT_TOP))
            tl = fitz.get_text_length(text, fontname="helv", fontsize=24)
            anchor = fitz.Point(x0 + tx * PLOTW, TITLEH + PLOT_TOP + ty * (PLOT_BOT - PLOT_TOP))
            page.insert_text((anchor.x - (tl if align == "right" else 0), anchor.y),
                             text, fontname="helv", fontsize=24)
            x_lo = anchor.x - (tl if align == "right" else 0.0)
            start = fitz.Point(x_lo + tl + 8 if tip.x >= anchor.x else x_lo - 8,
                               anchor.y - 6)
            sh = page.new_shape()
            sh.draw_line(start, tip)
            sh.finish(width=5, color=(0, 0, 0))
            d = tip - start
            n = (d.x ** 2 + d.y ** 2) ** 0.5
            ux, uy = d.x / n, d.y / n
            base = fitz.Point(tip.x - 16 * ux, tip.y - 16 * uy)
            sh.draw_polyline([tip, fitz.Point(base.x - 8 * uy, base.y + 8 * ux),
                              fitz.Point(base.x + 8 * uy, base.y - 8 * ux)])
            sh.finish(width=0, color=(0, 0, 0), fill=(0, 0, 0))
            sh.commit()

        arrow(0, 0.14, 0.80, "Initial wave", 0.34, 0.30)
        arrow(2, 0.80, 0.16, "Flu season", 0.58, 0.18, align="right")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    print(f"-> {os.path.relpath(OUT, ROOT)}  ({W:.0f} x {H:.0f} pt)")


main()
