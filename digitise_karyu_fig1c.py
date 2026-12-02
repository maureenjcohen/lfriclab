"""Digitise the atomic oxygen profile of Karyu et al. (2023) Fig. 1c.

Karyu, H., et al. (2023), Vertical-wind-induced cloud opacity variation in low
latitudes simulated by a Venus GCM, J. Geophys. Res. Planets 128, e2022JE007595.

Fig. 1c shows the O volume mixing ratio at solar zenith angle zero. Its axis is
labelled "log10 of ppmv", but the values are log10 of the mixing ratio itself:
read as ppmv, the SO2, H2O and CO curves on the same axis would be 1e6 times
below their known abundances (SO2 at -3.8 is 160 ppmv as a mixing ratio).

Page 4 is rendered with pdftoppm at 400 dpi and cropped to panel c. The axes
are calibrated on the plot frame (x: -12 at the left edge, -3 at the right)
and on the centres of the height labels 0-90 km. The curve is the purple pixels,
less the "O" label; its centre line is the mean of the per-row and per-column
pixel positions, averaged in 0.5 km bins and interpolated to whole kilometres.
Below about 64 km the curve leaves the plot at 1e-12.

Usage: python3 digitise_karyu_fig1c.py PDF [--out FILE]
  PDF    Karyu et al. (2023)
  --out  output table (default data/karyu2023_fig1c_O.txt)
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage

PAGE = 4
DPI = 400
CROP = (2440, 520, 820, 1180)               # x, y, width, height in pixels
X_FRAME = (38.0, 647.0)                     # pixel centres of the frame edges
X_RANGE = (-12.0, -3.0)                     # log10 mixing ratio at those edges
Y_LABELS = np.array([121.0, 226.0, 334.0, 441.0, 547.0,
                     653.5, 761.0, 868.0, 973.0, 1079.5])
Z_LABELS = np.arange(90.0, -1.0, -10.0)     # km
LABEL_BOX = (250, 290, 210, 245)            # y0, y1, x0, x1 of the "O" label


def render(pdf):
    with tempfile.TemporaryDirectory() as tmp:
        x, y, w, h = CROP
        stem = os.path.join(tmp, 'fig')
        subprocess.run(['pdftoppm', '-f', str(PAGE), '-l', str(PAGE),
                        '-r', str(DPI), '-x', str(x), '-y', str(y),
                        '-W', str(w), '-H', str(h), '-png', pdf, stem],
                       check=True)
        png = [f for f in os.listdir(tmp) if f.endswith('.png')][0]
        return np.asarray(Image.open(os.path.join(tmp, png)).convert('RGB')).astype(int)


def curve_pixels(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    purple = (r > 110) & (r < 230) & (b > 170) & (g < 110)
    lab, n = ndimage.label(purple, structure=np.ones((3, 3)))
    keep = np.zeros_like(purple)
    y0, y1, x0, x1 = LABEL_BOX
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        part = lab == i
        if part.sum() < 50:
            continue
        cy = 0.5 * (sl[0].start + sl[0].stop)
        cx = 0.5 * (sl[1].start + sl[1].stop)
        if y0 <= cy <= y1 and x0 <= cx <= x1:
            continue
        keep |= part
    return np.nonzero(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('pdf')
    ap.add_argument('--out', default=os.path.join('data', 'karyu2023_fig1c_O.txt'))
    args = ap.parse_args()

    ys, xs = curve_pixels(render(args.pdf))
    pts = np.array([(y, xs[ys == y].mean()) for y in np.unique(ys)]
                   + [(ys[xs == x].mean(), x) for x in np.unique(xs)])
    z = np.polyval(np.polyfit(Y_LABELS, Z_LABELS, 1), pts[:, 0])
    lv = X_RANGE[0] + (X_RANGE[1] - X_RANGE[0]) * (pts[:, 1] - X_FRAME[0]) \
        / (X_FRAME[1] - X_FRAME[0])
    order = np.argsort(z)
    z, lv = z[order], lv[order]
    edges = np.arange(np.floor(2 * z.min()) / 2, z.max(), 0.5)
    zb, lb = [], []
    for e in edges:
        sel = (z >= e) & (z < e + 0.5)
        if sel.any():
            zb.append(e + 0.25)
            lb.append(lv[sel].mean())
    zg = np.arange(np.ceil(zb[0]), np.floor(zb[-1]) + 0.01, 1.0)
    lg = np.interp(zg, zb, lb)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    header = ('Atomic O at solar zenith angle 0, digitised from Karyu et al. (2023) '
              'Fig. 1c\nby digitise_karyu_fig1c.py. Columns: height (km), '
              'log10 of the O volume mixing ratio.')
    np.savetxt(args.out, np.c_[zg, lg], fmt='%.2f', header=header)
    print(f'{len(zg)} levels, {zg[0]:.0f}-{zg[-1]:.0f} km, written to {args.out}')


if __name__ == '__main__':
    main()
