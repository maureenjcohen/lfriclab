"""Check and plot the LW cloud-mode band averages made by run_scatter_lw.

Reads the four <slot>_lw_314_venus.avg files (Cscatter_average output: per
band, absorption and scattering coefficients in m-1 at the mode's number
density, and the asymmetry factor), checks that every one of the 314 bands
is present and finite, reports negative values and the bands where the
modes are inert, and plots extinction, single-scattering albedo and
asymmetry factor against the band-centre wavelength.

The band edges are those of mk_sp_lw_314_venus_skel: bands 1-115 uniform in
wavelength over 1.0-5.0 um, bands 116-314 10 cm-1 wide from 2000 to 10 cm-1.

Usage: python3 cloud_lw_avg_check.py DIR [--out FILE]
  DIR    directory holding the four .avg files
  --out  figure (default outputs/cloud_lw_avg_check.png)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES = [("soot", "mode 1 (75 %)"), ("sulphuric", "mode 2 (75 %)"),
         ("oceanic", "mode 2′ (95.6 %)"), ("ash", "mode 3 (95.6 %)")]
N_BAND = 314
INERT = 1.0e-20         # m-1; below this a band counts as inert


def band_centres_um():
    """Band-centre wavelengths (um), bands 1-314."""
    edges = []
    for lo, hi, width in ((1.0, 1.2, 0.01), (1.2, 2.4, 0.02),
                          (2.4, 3.3, 0.05), (3.3, 5.0, 0.1)):
        n = int(round((hi - lo) / width))
        edges += [round(lo + i * width, 6) for i in range(n)]
    edges.append(5.0)
    centres = [0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])]
    for nu in range(2000, 10, -10):
        centres.append(1.0e4 / (nu - 5.0))
    return np.array(centres)


def read_avg(path):
    """Band, absorption, scattering, asymmetry rows of a .avg file."""
    rows = []
    with open(path) as f:
        for line in f:
            fields = line.split()
            if len(fields) == 4 and fields[0].isdigit():
                rows.append([float(v) for v in fields])
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dir")
    parser.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "outputs",
        "cloud_lw_avg_check.png"))
    args = parser.parse_args()
    wl = band_centres_um()
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for slot, label in MODES:
        d = read_avg(os.path.join(args.dir, f"{slot}_lw_314_venus.avg"))
        bands = d[:, 0].astype(int)
        ok = (len(d) == N_BAND and np.array_equal(bands,
                                                  np.arange(1, N_BAND + 1))
              and np.all(np.isfinite(d)))
        absn, scat, g = d[:, 1], d[:, 2], d[:, 3]
        ext = absn + scat
        live = ext > INERT
        inert = bands[~live]
        neg = bands[(absn < 0) & live]
        print(f"{slot:9s} {label}: {len(d)} bands, all present and finite: "
              f"{ok}; inert bands {inert.min() if inert.size else '-'}-"
              f"{inert.max() if inert.size else '-'} ({inert.size}); "
              f"negative absorption in live bands: {list(neg) or 'none'}; "
              f"live SSA {np.min(scat[live] / ext[live]):.3g}-"
              f"{np.max(scat[live] / ext[live]):.3g}, g "
              f"{np.min(g[live]):.3f}-{np.max(g[live]):.3f}")
        axes[0].plot(wl[live], ext[live], label=label)
        axes[1].plot(wl[live], scat[live] / ext[live], label=label)
        axes[2].plot(wl[live], g[live], label=label)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("extinction (m$^{-1}$)")
    axes[1].set_ylabel("single-scattering albedo")
    axes[2].set_ylabel("asymmetry factor g")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("band-centre wavelength (µm)")
    axes[2].set_xticks([1, 2, 5, 10, 25, 50, 100])
    axes[2].set_xticklabels(["1", "2", "5", "10", "25", "50", "100"])
    for ax in axes:
        ax.axvline(25, color="grey", ls=":", lw=0.8)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    axes[0].set_title("LW cloud optics, band averages (Planck 300 K); "
                      "inert bands beyond 86 µm not shown", loc="left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
