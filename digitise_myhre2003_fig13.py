"""Digitise the refractive index n of 76.4 wt % H2SO4 from Myhre et al. (2003) Fig. 13.

Lund Myhre, C. E., Christensen, D. H., Nicolaisen, F. M. and Nielsen, C. J.
(2003), Spectroscopic study of aqueous H2SO4 at different temperatures and
compositions: variations in dissociation and optical properties,
J. Phys. Chem. A 107, 1979-1991.

Fig. 13 plots n(nu) at 298 K for 76.4, 58.5 and 38.8 wt % H2SO4, the first
two displaced upwards by 0.2 and 0.1, over 7500 cm-1 to the right frame at
about 105 cm-1. The paper's tables stop at 400 cm-1, so below 400 cm-1 the
figure is the only source of n for strong acid. Below 400 cm-1 the three
curves rise steeply and cross; the 76.4 % curve, displaced most and of the
strongest acid, is the highest of the three, so it is taken as the topmost
ink in each pixel column. The 0.2 displacement is removed in the output.

In the PDF the figure is a 600 dpi bilevel image (page 7, third image),
extracted with pdfimages. The x axis is calibrated on the tick marks along
the top frame (7000-500 cm-1, every 500 cm-1) and extrapolated linearly
below 500 cm-1; the scan is skewed, the ticks along the bottom frame sitting
about 4 px left of the top ones, so the calibration is shifted linearly
with row between the two. The y axis is linear through the left-hand ticks,
2.8 to 1.2 in steps of 0.1. The trace starts below the top tick marks;
right-hand tick marks are masked where the curves cross them, and the
legend text above the 76.4 % curve is masked.

In each pixel column (about 4.8 cm-1 wide) the ink is split into runs,
joining runs a few rows apart (more across a masked tick); runs shorter
than the stroke is thick are stray edge pixels and are dropped. The topmost
run is taken as the curve, its mean row as n, its extreme rows as the
range. Where the curve is steep a column's run spans a wide range of n, and
the mean is the curve's value at the column's centre. Below the curve's
far-infrared minimum (near 270 cm-1) the strokes of the three curves touch
in places, so a column's topmost run can take in the next curve. There the
76.4 % stroke is located row by row instead: in each row it is the leftmost
ink right of the minimum, and its centre is half a stroke width in from
that run's left edge, which stays the 76.4 % curve's own where the next
stroke touches it. The row centres falling in each pixel column are
averaged, and the run count is written as 0 for these columns. Where the
curves rise together near 590 cm-1 the topmost run can still take in part
of the next curve; the run count is written.

The calibration is checked against the tabulated n of 76 wt % at 298 K
(HITRAN-RI file myhreh2so4set1.dat, fourth data column) over 400-3500 cm-1:
the script prints the n offset and RMS difference, and the x shift that
minimises the RMS difference. The figure and the table agree to about 0.02
in n (0.004 over 400-500 cm-1, next to the far infrared), except on the
steep rises near 590 and 1200 cm-1, where the topmost run takes in the
curves below and n is low by up to 0.12.

Usage: python3 digitise_myhre2003_fig13.py PDF TABLE [--out FILE]
  PDF    Myhre et al. (2003)
  TABLE  myhreh2so4set1.dat from the HITRAN-RI archive
  --out  output table (default data/myhre2003_fig13_n76.txt)
"""
import argparse
import glob
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image

PAGE = 7
IMAGE = 2                           # third image on the page
DISPLACEMENT = 0.2                  # added to the 76.4 % curve in the figure
# x ticks (px) along the top and bottom frames, at 7000 ... 500 cm-1.
X_TICK_NU = np.arange(7000.0, 499.0, -500.0)
X_TICK_TOP_PX = np.array([306.0, 410.5, 515.0, 619.0, 723.0, 827.0, 931.0,
                          1034.5, 1138.0, 1242.0, 1346.0, 1450.0, 1554.5,
                          1659.0])
X_TICK_BOTTOM_PX = np.array([302.0, 406.5, 511.5, 615.5, 719.0, 823.0,
                             927.0, 1030.5, 1134.0, 1238.5, 1342.0, 1446.0,
                             1550.5, 1655.0])
X_TICK_TOP_ROW = 23.0               # mid-rows of the two rows of ticks
X_TICK_BOTTOM_ROW = 1122.0
# Left-hand y ticks (px) at n = 2.8 ... 1.2.
Y_TICK_PX = np.array([71.0, 132.5, 193.0, 255.0, 315.0, 376.0, 437.0, 498.0,
                      559.0, 619.0, 680.0, 739.5, 801.0, 862.0, 922.5,
                      983.5, 1044.0])
Y_TICK_N = np.linspace(2.8, 1.2, 17)
ROWS = (45, 1104)                   # below the top ticks, above the frame
COLS = (205, 1739)                  # inside the left and right frame
TICK_MASK_COL = 1716                # right-hand ticks start here
TICK_MASK_HALF = 4                  # rows masked either side of a tick
# Legend text (rows, cols): "T=298 K" and the 76.4 % label above its curve.
LEGEND_MASK = ((90, 140, 230, 440), (730, 785, 240, 795))
RUN_GAP = 4                         # rows; closer runs are one stroke
RUN_GAP_TICKS = 12                  # the same, across a masked tick
MIN_RUN = 3                         # px; shorter runs are stray edge pixels
ROW_GAP = 2                         # cols; closer runs in a row are one stroke
MAX_STROKE = 6                      # cols; a wider run in a row is two strokes
MINIMUM_SEARCH = (230.0, 330.0)     # cm-1; the 76.4 % curve's far-IR minimum
CHECK_RANGE = (400.0, 3500.0)       # cm-1, for the check against the table
TABLE_COLUMN = 5                    # 76 wt %, 298 K in myhreh2so4set1.dat
N_TABLE = 4733                      # rows of each of the n and k blocks


def extract(pdf):
    """Return Fig. 13 as a boolean array, True where there is ink."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-f", str(PAGE), "-l", str(PAGE),
                        "-png", pdf, os.path.join(tmp, "fig")], check=True)
        images = sorted(glob.glob(os.path.join(tmp, "fig-*.png")))
        return np.array(Image.open(images[IMAGE])).astype(bool)


def runs(rows, gap):
    """Split sorted row indices where they are more than gap apart."""
    breaks = np.nonzero(np.diff(rows) > gap)[0] + 1
    return np.split(rows, breaks)


def wavenumber(col, row):
    """Wavenumber (cm-1) of a pixel, allowing for the scan's skew."""
    top = np.polyfit(X_TICK_TOP_PX, X_TICK_NU, 1)
    shift = np.mean(X_TICK_BOTTOM_PX - X_TICK_TOP_PX)
    frac = (row - X_TICK_TOP_ROW) / (X_TICK_BOTTOM_ROW - X_TICK_TOP_ROW)
    return np.polyval(top, col - shift * frac)


def rising_branch(ink, col_min, row_max):
    """Row, stroke-centre column pairs on the topmost curve's rising branch.

    Below its minimum the topmost curve rises to the right of col_min, and
    in every row its stroke is the leftmost ink there. Where the next curve
    touches it the leftmost run holds both strokes, but its left edge is
    still the topmost curve's, so the centre is put half a stroke width in
    from that edge. The width is the median of the leftmost runs no wider
    than MAX_STROKE, which hold one stroke.
    """
    edges = []
    for row in range(ROWS[0], row_max + 1):
        cols = np.nonzero(ink[row, col_min:COLS[1]])[0] + col_min
        if cols.size == 0:
            continue
        parts = [p for p in runs(cols, ROW_GAP) if p.size >= MIN_RUN]
        if parts:
            edges.append((row, parts[0][0], parts[0].size))
    edges = np.array(edges)
    single = edges[:, 2] <= MAX_STROKE
    half = (np.median(edges[single, 2]) - 1.0) / 2.0
    return edges[:, 0], edges[:, 1] + half


def trace(ink):
    """Wavenumber, n (centroid, min, max) and run count per column.

    On the rising branch the run count is written as 0: those columns
    average the row-by-row stroke centres that fall in them.
    """
    y_fit = np.polyfit(Y_TICK_PX, Y_TICK_N, 1)
    ink = ink.copy()
    for row in Y_TICK_PX:
        r = int(round(row))
        ink[r - TICK_MASK_HALF:r + TICK_MASK_HALF + 1,
            TICK_MASK_COL:COLS[1]] = False
    for r0, r1, c0, c1 in LEGEND_MASK:
        ink[r0:r1, c0:c1] = False
    tops = {}
    for col in range(COLS[0], COLS[1]):
        rows = np.nonzero(ink[ROWS[0]:ROWS[1], col])[0] + ROWS[0]
        if rows.size == 0:
            continue
        parts = [p for p in runs(rows, RUN_GAP_TICKS
                                 if col >= TICK_MASK_COL else RUN_GAP)
                 if p.size >= MIN_RUN]
        if parts:
            tops[col] = (parts[0], len(parts))
    # The far-infrared minimum: the lowest top run in MINIMUM_SEARCH.
    near = [c for c in tops
            if MINIMUM_SEARCH[0] <= wavenumber(c, tops[c][0].mean())
            <= MINIMUM_SEARCH[1]]
    col_min = max(near, key=lambda c: tops[c][0].mean())
    out = []
    for col in sorted(tops):
        if col > col_min:
            break
        top, n_parts = tops[col]
        out.append((wavenumber(col, top.mean()),
                    np.polyval(y_fit, top.mean()) - DISPLACEMENT,
                    np.polyval(y_fit, top.max()) - DISPLACEMENT,
                    np.polyval(y_fit, top.min()) - DISPLACEMENT,
                    n_parts))
    rows, centres = rising_branch(ink, col_min,
                                  int(tops[col_min][0].max()))
    nu = wavenumber(centres, rows)
    n = np.polyval(y_fit, rows) - DISPLACEMENT
    bins = np.floor(centres).astype(int)
    for col in np.unique(bins):
        sel = bins == col
        out.append((nu[sel].mean(), n[sel].mean(), n[sel].min(),
                    n[sel].max(), 0))
    return np.array(sorted(out, key=lambda r: -r[0]))


def read_table(path):
    """Wavenumber and n of 76 wt % at 298 K from myhreh2so4set1.dat."""
    rows = []
    with open(path) as f:
        for line in f:
            fields = line.split()
            if len(fields) != 7:
                continue
            try:
                rows.append([float(v) for v in fields])
            except ValueError:
                continue
    if len(rows) != 2 * N_TABLE:
        raise SystemExit(f"{path}: {len(rows)} data rows, expected "
                         f"{2 * N_TABLE}")
    n_block = np.array(rows[:N_TABLE])
    order = np.argsort(n_block[:, 0])
    return n_block[order, 0], n_block[order, TABLE_COLUMN]


def check(data, nu_tab, n_tab):
    """Offset and RMS of digitised minus tabulated n; best x shift."""
    sel = (data[:, 0] >= CHECK_RANGE[0]) & (data[:, 0] <= CHECK_RANGE[1])
    nu, n = data[sel, 0], data[sel, 1]
    diff = n - np.interp(nu, nu_tab, n_tab)
    shifts = np.arange(-60.0, 60.5, 1.0)
    rms = [np.sqrt(np.mean((n - np.interp(nu + s, nu_tab, n_tab)) ** 2))
           for s in shifts]
    best = shifts[int(np.argmin(rms))]
    print(f"check over {CHECK_RANGE[0]:.0f}-{CHECK_RANGE[1]:.0f} cm-1, "
          f"{sel.sum()} columns: mean(digitised - table) = "
          f"{diff.mean():+.4f}, RMS = {np.sqrt(np.mean(diff ** 2)):.4f}; "
          f"RMS is least ({min(rms):.4f}) with the digitised wavenumbers "
          f"shifted by {best:+.0f} cm-1")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pdf")
    parser.add_argument("table")
    parser.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data",
        "myhre2003_fig13_n76.txt"))
    args = parser.parse_args()
    data = trace(extract(args.pdf))
    check(data, *read_table(args.table))
    np.savetxt(args.out, data[::-1], fmt="%.1f %.4f %.4f %.4f %d",
               header="Myhre et al. (2003) Fig. 13, n of 76.4 wt % H2SO4, "
                      "298 K, displacement of 0.2 removed; topmost ink run "
                      "per pixel column\n"
                      "nu_cm-1 n_centroid n_min n_max n_runs")
    print(f"{len(data)} columns, {data[-1, 0]:.1f}-{data[0, 0]:.1f} cm-1 "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
