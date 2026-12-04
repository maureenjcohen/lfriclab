"""Digitise the absorption index k of 72 wt % H2SO4 from Myhre et al. (2003) Fig. 16.

Lund Myhre, C. E., Christensen, D. H., Nicolaisen, F. M. and Nielsen, C. J.
(2003), Spectroscopic study of aqueous H2SO4 at different temperatures and
compositions: variations in dissociation and optical properties,
J. Phys. Chem. A 107, 1979-1991.

Fig. 16 (top panel) plots k(nu) of 72 wt % H2SO4 at 298 K from the
Kramers-Kronig transformation of a 7500-20 cm-1 reflectance spectrum (solid)
and of the 7500-500 cm-1 part alone (dotted). The solid curve runs to about
80 cm-1; the paper's tables stop at 400 cm-1, so below 400 cm-1 this figure
is the only source of k for strong acid. Below about 520 cm-1 only the solid
curve is drawn.

In the PDF the figure is a 600 dpi bilevel image (page 9, first image),
extracted with pdfimages. The x axis is calibrated on the top panel's own
tick marks (7000-1000 cm-1), which sit about 8 px right of the lower panel's,
and extrapolated linearly below 1000 cm-1. The y axis is linear through the
right-hand ticks, 0.00-0.95 in steps of 0.05, and the top frame (1.00).
Right-hand tick marks are masked where the curve's tail crosses them.

In each pixel column (about 5.9 cm-1 wide) the ink is split into runs,
joining runs a few rows apart, since the steep strokes of the far-infrared
band are broken by small gaps; runs shorter than the stroke is thick are
stray edge pixels and are dropped. The topmost run is taken as the curve,
its mean row as k, its extreme rows as the range. Where the curve is steep
a column's run spans a wide range of k, and the mean is the curve's value
at the column's centre. Where the dotted curve lies above the solid one
(above 520 cm-1 only) the topmost run is the dotted curve; the run count is
written so such columns can be told apart.

The calibration is checked against the tabulated k of the same solution
(72 wt %, 298 K; HITRAN-RI file myhreh2so4set2.dat, fourth data column)
over 520-3500 cm-1: the script prints the k offset and RMS difference, and
the x shift that minimises the RMS difference. The figure and the table
are not the same data: between the bands they agree to about 0.03 in k,
and at the 440 cm-1 band to 2 %, but the figure's band peaks over
550-1200 cm-1 are 7-20 % below the table's.

Usage: python3 digitise_myhre2003_fig16.py PDF TABLE [--out FILE]
  PDF    Myhre et al. (2003)
  TABLE  myhreh2so4set2.dat from the HITRAN-RI archive
  --out  output table (default data/myhre2003_fig16_k72.txt)
"""
import argparse
import glob
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image

PAGE = 9
# Top-panel x ticks (px) and their wavenumbers (cm-1).
X_TICK_PX = np.array([355.5, 524.5, 693.5, 861.5, 1030.5, 1199.5, 1369.0])
X_TICK_NU = np.arange(7000.0, 999.0, -1000.0)
# Right-hand y ticks (px) at k = 0.95 ... 0.00, and the top frame at 1.00.
Y_TICK_PX = np.array([39.5, 107.5, 174.5, 242.5, 309.5, 376.5, 444.5, 512.5,
                      580.5, 648.5, 715.5, 784.0, 851.0, 918.0, 985.5,
                      1053.5, 1121.5, 1190.0, 1258.0, 1325.5, 1393.0])
Y_TICK_K = np.linspace(1.0, 0.0, 21)
ROWS = (62, 1401)                   # below the top ticks, above the frame
COLS = (272, 1532)                  # inside the left and right frame
TICK_MASK_COL = 1505                # right-hand ticks start here
TICK_MASK_HALF = 5                  # rows masked either side of a tick
RUN_GAP = 4                         # rows; closer runs are one stroke
RUN_GAP_TICKS = 14                  # the same, across a masked tick
MIN_RUN = 3                         # rows; shorter runs are stray edge pixels
CHECK_RANGE = (520.0, 3500.0)       # cm-1, for the check against the table
TABLE_COLUMN = 5                    # 72 wt %, 298 K in myhreh2so4set2.dat
N_TABLE = 4733                      # rows of each of the n and k blocks


def extract(pdf):
    """Return Fig. 16 as a boolean array, True where there is ink."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-f", str(PAGE), "-l", str(PAGE),
                        "-png", pdf, os.path.join(tmp, "fig")], check=True)
        first = sorted(glob.glob(os.path.join(tmp, "fig-*.png")))[0]
        return np.array(Image.open(first)).astype(bool)


def runs(rows, gap):
    """Split sorted row indices where they are more than gap apart."""
    breaks = np.nonzero(np.diff(rows) > gap)[0] + 1
    return np.split(rows, breaks)


def trace(ink):
    """Wavenumber, k (centroid, min, max) and run count per column."""
    x_fit = np.polyfit(X_TICK_PX, X_TICK_NU, 1)
    y_fit = np.polyfit(Y_TICK_PX, Y_TICK_K, 1)
    ink = ink.copy()
    for row in Y_TICK_PX[1:]:
        r = int(round(row))
        ink[r - TICK_MASK_HALF:r + TICK_MASK_HALF + 1,
            TICK_MASK_COL:COLS[1]] = False
    out = []
    for col in range(COLS[0], COLS[1]):
        rows = np.nonzero(ink[ROWS[0]:ROWS[1], col])[0] + ROWS[0]
        if rows.size == 0:
            continue
        parts = [p for p in runs(rows, RUN_GAP_TICKS
                                 if col >= TICK_MASK_COL else RUN_GAP)
                 if p.size >= MIN_RUN]
        if not parts:
            continue
        top = parts[0]
        out.append((np.polyval(x_fit, col),
                    np.polyval(y_fit, top.mean()),
                    np.polyval(y_fit, top.max()),
                    np.polyval(y_fit, top.min()),
                    len(parts)))
    return np.array(out)


def read_table(path):
    """Wavenumber and k of 72 wt % at 298 K from myhreh2so4set2.dat."""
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
    k_block = np.array(rows[N_TABLE:])
    order = np.argsort(k_block[:, 0])
    return k_block[order, 0], k_block[order, TABLE_COLUMN]


def check(data, nu_tab, k_tab):
    """Offset and RMS of digitised minus tabulated k; best x shift."""
    sel = (data[:, 0] >= CHECK_RANGE[0]) & (data[:, 0] <= CHECK_RANGE[1])
    nu, k = data[sel, 0], data[sel, 1]
    diff = k - np.interp(nu, nu_tab, k_tab)
    shifts = np.arange(-60.0, 60.5, 1.0)
    rms = [np.sqrt(np.mean((k - np.interp(nu + s, nu_tab, k_tab)) ** 2))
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
        "myhre2003_fig16_k72.txt"))
    args = parser.parse_args()
    data = trace(extract(args.pdf))
    check(data, *read_table(args.table))
    np.savetxt(args.out, data[::-1], fmt="%.1f %.4f %.4f %.4f %d",
               header="Myhre et al. (2003) Fig. 16, k of 72 wt % H2SO4, "
                      "298 K, solid curve (7500-20 cm-1 transformation); "
                      "topmost ink run per pixel column\n"
                      "nu_cm-1 k_centroid k_min k_max n_runs")
    print(f"{len(data)} columns, {data[-1, 0]:.1f}-{data[0, 0]:.1f} cm-1 "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
