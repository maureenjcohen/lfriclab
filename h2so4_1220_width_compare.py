"""Compare the width of the H2SO4 vapour 1220 cm-1 band at 423, 478 and 573 K.

Sources:
  423 K  Hintze et al. (2003) Fig. 1 (data/hintze2003_fig1.txt) and
         Supporting Information Fig. 2S (data/hintze2003_fig2S.txt),
         absorbance less a 0.0033 baseline (the band-free level near 1300 cm-1).
  478 K  Majkowski et al. (1978) Fig. 4, absorption coefficient
         (atm-1 cm-1), digitised here from the figure's 150 dpi image.
  573 K  Dunayevskiy et al. (2023), h2so4_300c_8um.txt, absorbance per ppm m.

Widths are read from features above the band's Q branch, where the
1157 cm-1 band does not overlap: the Q-R branch separation, and the point
above the R branch where the profile falls to half the R-branch maximum.
For a rotational band contour both scale roughly as sqrt(T). A rotational
contour's P-R separation from Chackalackal & Stafford (1966), 27 cm-1 at
~475 K, is printed alongside. Writes a table and a figure of the profiles,
each normalised to its R-branch maximum.

Usage: python3 h2so4_1220_width_compare.py MAJKOWSKI_PDF DUNAYEVSKIY_TXT
       [--outdir DIR]
"""
import argparse
import glob
import os
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE_423 = 0.0033
# Majkowski Fig. 4 (page 2, fifth image): tick pixels and values.
MAJ_X_PX = np.array([45, 97, 151, 204, 258, 310, 361, 414, 465])
MAJ_X_NU = np.arange(1180.0, 1261.0, 10.0)
MAJ_Y_PX = np.array([261.5, 210, 158.5, 107.5, 56, 4])
MAJ_Y_K = np.arange(0.0, 21.0, 4.0)


def majkowski_fig4(pdf):
    """Wavenumber and absorption coefficient digitised from Fig. 4."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-f", "2", "-l", "2", "-png", pdf,
                        os.path.join(tmp, "m")], check=True)
        image = sorted(glob.glob(os.path.join(tmp, "m-*.png")))[4]
        ink = np.array(Image.open(image).convert("L")) < 110
    y_fit = np.polyfit(MAJ_Y_PX, MAJ_Y_K, 1)
    out = []
    for col in range(56, 461):              # inside the frame and y ticks
        rows = np.nonzero(ink[13:251, col])[0] + 13
        if col > 330:                        # skip the label at top right
            rows = rows[rows > 115]
        if rows.size:
            out.append((np.interp(col, MAJ_X_PX, MAJ_X_NU),
                        np.polyval(y_fit, np.median(rows))))
    nu, k = np.array(out).T
    # A tick mark at 1200 cm-1 and the frame corner above 1256 cm-1 are
    # picked up with the curve; a 5-column running median removes the
    # first, the cut the second.
    k = np.array([np.median(k[max(i - 2, 0):i + 3]) for i in range(k.size)])
    keep = nu < 1256
    return nu[keep], k[keep]


def dunayevskiy(path):
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append([float(v) for v in line.replace(",", " ").split()[:2]])
            except ValueError:
                continue
    d = np.array([r for r in rows if len(r) == 2])
    d = d[np.argsort(d[:, 0])]
    return d[:, 0], d[:, 1]


def widths(nu, a):
    """Q and R positions, R/Q height ratio, half-R point above R."""
    m = (nu > 1212) & (nu < 1228)
    q, a_q = nu[m][np.argmax(a[m])], a[m].max()
    m = (nu > 1228) & (nu < 1245)
    r, a_r = nu[m][np.argmax(a[m])], a[m].max()
    half = nu[(nu > r) & (a < a_r / 2)].min()
    return q, r, a_r / a_q, half, a_r


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("majkowski_pdf")
    parser.add_argument("dunayevskiy_txt")
    parser.add_argument("--outdir", default=os.path.join(HERE, "outputs"))
    args = parser.parse_args()
    f1 = np.loadtxt(os.path.join(HERE, "data", "hintze2003_fig1.txt"))
    f2 = np.loadtxt(os.path.join(HERE, "data", "hintze2003_fig2S.txt"))
    sources = {
        "Hintze Fig. 1, 423 K": (f1[:, 0], f1[:, 1] - BASELINE_423),
        "Hintze Fig. 2S, 423 K": (f2[:, 0], f2[:, 1] - BASELINE_423),
        "Majkowski Fig. 4, 478 K": majkowski_fig4(args.majkowski_pdf),
        "Dunayevskiy, 573 K": dunayevskiy(args.dunayevskiy_txt),
    }
    lines = [f"{'source':24s} {'Q':>7s} {'R':>7s} {'Q-R':>5s} {'R/Q':>5s} "
             f"{'half-R':>7s} {'half-R - 1220.1':>15s}"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (nu, a) in sources.items():
        q, r, ratio, half, a_r = widths(nu, a)
        lines.append(f"{name:24s} {q:7.1f} {r:7.1f} {r - q:5.1f} "
                     f"{ratio:5.2f} {half:7.1f} {half - 1220.1:15.1f}")
        m = (nu > 1180) & (nu < 1262)
        ax.plot(nu[m], a[m] / a_r, lw=1, label=name)
    lines.append("Chackalackal & Stafford, ~475 K: Q 1223, R 1236, Q-R 13, "
                 "P-R 27 cm-1")
    lines.append(f"sqrt(T/423 K): 478 K {np.sqrt(478 / 423):.3f}, "
                 f"573 K {np.sqrt(573 / 423):.3f}")
    ax.set_xlabel("wavenumber (cm$^{-1}$)")
    ax.set_ylabel("absorption / R-branch maximum")
    ax.set_title("H$_2$SO$_4$ vapour, 1220 cm$^{-1}$ band")
    ax.legend()
    os.makedirs(args.outdir, exist_ok=True)
    fig.savefig(os.path.join(args.outdir, "h2so4_1220_width_compare.png"),
                dpi=120, bbox_inches="tight")
    text = "\n".join(lines)
    with open(os.path.join(args.outdir, "h2so4_1220_width_compare.txt"),
              "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
