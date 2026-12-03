"""Extract the H2SO4 vapour spectra of Hintze et al. (2003), Figs. 1S and 2S.

Supporting Information of Hintze, P. E., Kjaergaard, H. G., Vaida, V. and
Burkholder, J. B. (2003), J. Phys. Chem. A 107, 1112-1118 (jp0263626_s1.pdf).

Fig. 1S (page 3) is the vapour absorbance spectrum, 500-4000 cm-1, at 150 C,
100 cm path; Fig. 2S (page 4) is the same with the H2O and SO3 reference
spectra subtracted. Both are vector graphics: the curve is a polyline whose
x coordinates sit on a 0.24 pt grid (1.9 cm-1), several points per grid
column. The curve is every subpath of more than five points; the axes are
calibrated on the frame ends (500 and 4000 cm-1) and on the nine y ticks
(0.00-0.40), all read from the same content stream. Each output row is one
grid column: wavenumber, and the mean, minimum and maximum absorbance of the
points in it, as printed, with no baseline correction.

Usage: python3 extract_hintze2003_si.py PDF [--figure 1S|2S] [--out FILE]
  PDF       Supporting Information of Hintze et al. (2003)
  --figure  1S (unsubtracted) or 2S (H2O and SO3 subtracted; default)
  --out     output table (default data/hintze2003_fig<figure>.txt)
"""
import argparse
import os
import re

import numpy as np
import pypdf

PAGES = {"1S": 3, "2S": 4}
NU_RANGE = (500.0, 4000.0)
Y_TICKS = np.arange(0.0, 0.401, 0.05)


def subpaths(pdf, page):
    """Subpaths (lists of x, y in pt) drawn with m and l on a page."""
    contents = pypdf.PdfReader(pdf).pages[page - 1]["/Contents"]
    if not isinstance(contents, pypdf.generic.ArrayObject):
        contents = [contents]
    stream = "".join(c.get_object().get_data().decode("latin1")
                     for c in contents)
    paths = []
    for match in re.finditer(r"([-\d.]+) ([-\d.]+) ([ml])\b", stream):
        point = (float(match.group(1)), float(match.group(2)))
        if match.group(3) == "m":
            paths.append([point])
        else:
            paths[-1].append(point)
    return paths


def calibrate(paths):
    """Frame x limits and y tick positions from the axis subpaths."""
    two = [p for p in paths if len(p) == 2]
    frame_x = [p for p in two if p[0][1] == p[1][1] and
               abs(p[1][0] - p[0][0]) > 400]
    x_left, x_right = sorted((frame_x[0][0][0], frame_x[0][1][0]))
    ticks = sorted(p[0][1] for p in two if p[0][1] == p[1][1] and
                   abs(p[1][0] - p[0][0]) < 5 and p[1][0] == x_left)
    if len(ticks) != len(Y_TICKS):
        raise RuntimeError(f"found {len(ticks)} y ticks, "
                           f"expected {len(Y_TICKS)}")
    return x_left, x_right, np.polyfit(ticks, Y_TICKS, 1)


def extract(pdf, figure):
    paths = subpaths(pdf, PAGES[figure])
    x_left, x_right, y_fit = calibrate(paths)
    pts = np.array([q for p in paths if len(p) > 5 for q in p])
    rows = []
    for x in np.unique(pts[:, 0]):
        a = np.polyval(y_fit, pts[pts[:, 0] == x, 1])
        nu = NU_RANGE[0] + (x - x_left) * (NU_RANGE[1] - NU_RANGE[0]) / (
            x_right - x_left)
        rows.append((nu, a.mean(), a.min(), a.max()))
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pdf")
    parser.add_argument("--figure", choices=sorted(PAGES), default="2S")
    parser.add_argument("--out")
    args = parser.parse_args()
    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data",
        f"hintze2003_fig{args.figure}.txt")
    data = extract(args.pdf, args.figure)
    np.savetxt(out, data, fmt="%.3f %.5f %.5f %.5f",
               header=f"Hintze et al. (2003) Fig. {args.figure}, H2SO4 "
                      "vapour, 423 K, absorbance as printed\n"
                      "nu_cm-1 A_mean A_min A_max")
    print(f"{len(data)} columns, {data[0, 0]:.1f}-{data[-1, 0]:.1f} cm-1 "
          f"-> {out}")


if __name__ == "__main__":
    main()
