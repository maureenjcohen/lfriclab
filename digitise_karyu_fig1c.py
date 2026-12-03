"""Digitise the O, SO2 and CO profiles of Karyu et al. (2023) Fig. 1c.

Karyu, H., et al. (2023), Vertical-wind-induced cloud opacity variation in low
latitudes simulated by a Venus GCM, J. Geophys. Res. Planets 128, e2022JE007595.

Fig. 1c shows the O volume mixing ratio at solar zenith angle zero, and the
initial SO2 and CO volume mixing ratios, among others. Its axis is
labelled "log10 of ppmv", but the values are log10 of the mixing ratio itself:
read as ppmv, the SO2, H2O and CO curves on the same axis would be 1e6 times
below their known abundances (SO2 at -3.8 is 160 ppmv as a mixing ratio).

Page 4 is rendered with pdftoppm at 400 dpi and cropped to panel c. The axes
are calibrated on the plot frame (x: -12 at the left edge, -3 at the right)
and on the centres of the height labels 0-90 km. A curve is the pixels of its
colour (O purple, SO2 red, CO green), less its label; its centre line is the
mean of the per-row pixel positions and, in columns that cross the curve once,
the per-column positions, averaged in 0.5 km bins and interpolated to whole
kilometres. Below about 64 km the O curve leaves the plot at 1e-12. Where
another curve hides one, the gap is bridged by the interpolation.

Usage: python3 digitise_karyu_fig1c.py PDF [--species O|SO2|CO] [--out FILE]
  PDF        Karyu et al. (2023)
  --species  curve to digitise (default O)
  --out      output table (default data/karyu2023_fig1c_<species>.txt)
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

# Colour test and label box (y0, y1, x0, x1 in pixels) of each curve
SPECIES = {
    'O': (lambda r, g, b: (r > 110) & (r < 230) & (b > 170) & (g < 110),
          (250, 290, 210, 245)),
    'SO2': (lambda r, g, b: (r > 200) & (g < 130) & (b < 130),
            (370, 420, 370, 450)),
    'CO': (lambda r, g, b: (g > 150) & (r < 120) & (b < 100),
           (815, 860, 455, 525)),
}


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


def curve_pixels(img, species):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    colour, label_box = SPECIES[species]
    mask = colour(r, g, b)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    keep = np.zeros_like(mask)
    y0, y1, x0, x1 = label_box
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
    ap.add_argument('--species', choices=sorted(SPECIES), default='O')
    ap.add_argument('--out')
    args = ap.parse_args()
    out = args.out or os.path.join('data', f'karyu2023_fig1c_{args.species}.txt')

    ys, xs = curve_pixels(render(args.pdf), args.species)
    rows = [(y, xs[ys == y].mean()) for y in np.unique(ys)]
    cols = []
    for x in np.unique(xs):
        yc = np.sort(ys[xs == x])
        if yc[-1] - yc[0] < len(yc) + 2:
            cols.append((yc.mean(), x))
    pts = np.array(rows + cols)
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

    what = {'O': 'Atomic O at solar zenith angle 0',
            'SO2': 'Initial SO2', 'CO': 'Initial CO'}[args.species]
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    header = (f'{what}, digitised from Karyu et al. (2023) '
              'Fig. 1c\nby digitise_karyu_fig1c.py. Columns: height (km), '
              f'log10 of the {args.species} volume mixing ratio.')
    np.savetxt(out, np.c_[zg, lg], fmt='%.2f', header=header)
    print(f'{len(zg)} levels, {zg[0]:.0f}-{zg[-1]:.0f} km, written to {out}')


if __name__ == '__main__':
    main()
