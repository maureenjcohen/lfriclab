"""Digitise the H2SO4 vapour spectrum of Hintze et al. (2003) Fig. 1.

Hintze, P. E., Kjaergaard, H. G., Vaida, V. and Burkholder, J. B. (2003),
Vibrational and electronic spectroscopy of sulfuric acid vapor,
J. Phys. Chem. A 107, 1112-1118.

Fig. 1 is the vapour absorbance spectrum, 500-1550 cm-1, at 150 C, 1 cm-1
resolution, 100 cm path, with the H2O and SO3 reference spectra subtracted.
In the PDF it is a 600 dpi bilevel image (page 4, first image), extracted
with pdfimages. The axes are calibrated on the tick marks: x piecewise linear
through the ticks 500-1500 and the right frame edge (1550), because the tick
spacing drifts by about 1 cm-1 across the plot; y linear through 0.00-0.20.
In each pixel column inside the frame (about 0.6 cm-1 wide) the curve is the
mean row of its ink pixels; the lowest and highest ink rows are kept as the
column's range. The output is absorbance as printed, on the pixel-column
grid, with no baseline correction.

Usage: python3 digitise_hintze2003_fig1.py PDF [--out FILE]
  PDF    Hintze et al. (2003)
  --out  output table (default data/hintze2003_fig1.txt)
"""
import argparse
import glob
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image

PAGE = 4
X_TICK_PX = np.array([222.5, 390, 558, 725, 893, 1060, 1228, 1396,
                      1563.5, 1729.5, 1895, 1979.5])
X_TICK_NU = np.r_[np.arange(500, 1501, 100), 1550.0]
Y_TICK_PX = np.array([31, 252, 472, 693, 912.5])
Y_TICK_A = np.array([0.20, 0.15, 0.10, 0.05, 0.00])
ROWS = (33, 952)                            # inside the top and bottom frame
COLS = (227, 1976)                          # inside the left and right frame


def extract(pdf):
    """Return Fig. 1 as a boolean array, True where there is ink."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-f", str(PAGE), "-l", str(PAGE),
                        "-png", pdf, os.path.join(tmp, "fig")], check=True)
        first = sorted(glob.glob(os.path.join(tmp, "fig-*.png")))[0]
        return np.array(Image.open(first)).astype(bool)


def trace(ink):
    """Wavenumber, centroid, minimum and maximum absorbance per column."""
    y_fit = np.polyfit(Y_TICK_PX, Y_TICK_A, 1)
    out = []
    for col in range(COLS[0], COLS[1]):
        rows = np.nonzero(ink[ROWS[0]:ROWS[1], col])[0] + ROWS[0]
        if rows.size == 0:
            continue
        out.append((np.interp(col, X_TICK_PX, X_TICK_NU),
                    np.polyval(y_fit, rows.mean()),
                    np.polyval(y_fit, rows.max()),
                    np.polyval(y_fit, rows.min())))
    return np.array(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pdf")
    parser.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data",
        "hintze2003_fig1.txt"))
    args = parser.parse_args()
    data = trace(extract(args.pdf))
    np.savetxt(args.out, data, fmt="%.3f %.5f %.5f %.5f",
               header="Hintze et al. (2003) Fig. 1, H2SO4 vapour, 423 K, "
                      "absorbance as printed\n"
                      "nu_cm-1 A_centroid A_min A_max")
    print(f"{len(data)} columns, {data[0, 0]:.1f}-{data[-1, 0]:.1f} cm-1 "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
