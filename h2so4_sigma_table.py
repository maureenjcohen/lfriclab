"""Build the H2SO4 vapour absorption cross-section table for the LW file.

Recipe: ~/repos/lfric_venus_scoping/wp3_lw_radiation/h2so4_vapour_recipe.md
(decisions D1-D10, section 7). Input: data/hintze2003_fig2S.txt, the vapour
absorbance spectrum of Hintze et al. (2003), Supporting Information Fig. 2S,
423 K, H2O and SO3 subtracted, from extract_hintze2003_si.py.

Steps:
  1. Baseline: medians of band-free windows, linear between them, held
     constant beyond the end nodes; subtracted.
  2. The SO3 residual on the low wing of the 1465 cm-1 band is replaced by a
     straight line across BRIDGE.
  3. Absorbance is set to zero outside the band windows and negatives are
     clipped.
  4. The 1220 cm-1 Q branch is moved onto Hintze's 1220.1 cm-1 by a
     piecewise-linear remap of 1190-1290 cm-1 (end points fixed).
  5. Resampled to a 1 cm-1 grid, 500-4000 cm-1.
  6. Scaled to cross-section: the 550 cm-1 band alone to 0.26 x 180 km/mol,
     everything else together to 180 km/mol times the sum of the other
     Table 2 relative intensities, so the digitised ratios between those
     bands are kept. 1 km/mol = 1.6605e-19 cm/molecule.
The result is one table used at all temperatures and pressures (D3, D6).

Writes h2so4_sigma_423K.txt (wavenumber in cm-1, cross-section in
cm2/molecule), h2so4_sigma_check.txt (band strengths against Table 2) and
h2so4_sigma.png.

Usage: python3 h2so4_sigma_table.py [--outdir DIR]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S_REF = 180.0                                # km/mol, 1220 band (Majkowski)
KM_MOL_TO_CM_MOLEC = 1.0e5 / 6.02214076e23

# Band-free windows for the baseline, cm-1. 3790-3850 cm-1 is left out: the
# 3820 cm-1 combination band sits there.
BASELINE_WINDOWS = [(600, 780), (960, 1060), (1290, 1340), (1510, 1545),
                    (1600, 2150), (2400, 2600), (2750, 3450), (3720, 3785),
                    (3860, 4000)]
# Band windows, cm-1, with Hintze Table 2 relative intensities (OH stretch
# = 1). Overlapping bands share a window; their intensities are summed.
BANDS = [
    ("550", (500, 640), 0.26),
    ("834+891", (780, 1000), 0.33 + 1.68),
    ("1157+1220", (1070, 1295), 0.54 + 1.00),
    ("1465", (1340, 1520), 1.34),
    ("2278", (2220, 2312), 1.9e-2),
    ("2665", (2640, 2695), 5.8e-3),
    ("3609", (3490, 3720), 1.0),
    ("3820", (3790, 3850), 1.9e-2),
]
BRIDGE = (1368, 1400)                        # SO3 residual, cm-1
Q_1220 = 1220.1                              # Hintze Table 2, cm-1
REMAP = (1190, 1290)                         # remapped span, cm-1
SPLIT_1157_1220 = (1170, 1200)               # search range for the dip


def baseline(nu, a):
    nodes = [(nu[m].mean(), np.median(a[m])) for m in
             (((nu >= lo) & (nu <= hi)) for lo, hi in BASELINE_WINDOWS)]
    x, y = np.array(nodes).T
    return np.interp(nu, x, y)


def in_bands(nu, bands=BANDS):
    keep = np.zeros(nu.shape, bool)
    for _, (lo, hi), _ in bands:
        keep |= (nu >= lo) & (nu <= hi)
    return keep


def integral(nu, s, lo, hi):
    m = (nu >= lo) & (nu <= hi)
    return np.trapezoid(s[m], nu[m])


def build():
    d = np.loadtxt(os.path.join(HERE, "data", "hintze2003_fig2S.txt"))
    nu, a_raw = d[:, 0], d[:, 1]
    a = a_raw - baseline(nu, a_raw)
    m = (nu >= BRIDGE[0]) & (nu <= BRIDGE[1])
    ends = [np.argmin(abs(nu - BRIDGE[0])), np.argmin(abs(nu - BRIDGE[1]))]
    a[m] = np.interp(nu[m], nu[ends], a[ends])
    a = np.where(in_bands(nu), np.clip(a, 0.0, None), 0.0)

    m = (nu > 1212) & (nu < 1228)
    q_found = nu[m][np.argmax(a[m])]
    nu_new = nu.copy()
    m = (nu >= REMAP[0]) & (nu <= REMAP[1])
    nu_new[m] = np.interp(nu[m], [REMAP[0], q_found, REMAP[1]],
                          [REMAP[0], Q_1220, REMAP[1]])

    grid = np.arange(500.0, 4000.5, 1.0)
    a_grid = np.interp(grid, nu_new, a)
    a_grid[~in_bands(grid)] = 0.0

    sigma = np.zeros_like(a_grid)
    m550 = in_bands(grid, BANDS[:1])
    rest = in_bands(grid, BANDS[1:])
    s_550 = BANDS[0][2] * S_REF * KM_MOL_TO_CM_MOLEC
    s_rest = sum(b[2] for b in BANDS[1:]) * S_REF * KM_MOL_TO_CM_MOLEC
    sigma[m550] = a_grid[m550] * s_550 / integral(grid, a_grid * m550, 0, 4001)
    sigma[rest] = a_grid[rest] * s_rest / integral(grid, a_grid * rest, 0, 4001)
    return grid, sigma, (nu, a_raw, a), q_found


def check(grid, sigma, q_found):
    to_km = 1.0 / KM_MOL_TO_CM_MOLEC
    m = (grid >= SPLIT_1157_1220[0]) & (grid <= SPLIT_1157_1220[1])
    split = grid[m][np.argmin(sigma[m])]
    rows = []
    for name, (lo, hi), rel in BANDS:
        if name == "1157+1220":
            rows.append(("1157", integral(grid, sigma, lo, split), 0.54))
            rows.append(("1220", integral(grid, sigma, split, hi), 1.00))
        else:
            rows.append((name, integral(grid, sigma, lo, hi), rel))
    s1220 = [r[1] for r in rows if r[0] == "1220"][0]
    lines = [f"1220 Q branch found at {q_found:.1f} cm-1, moved to {Q_1220}",
             f"1157/1220 split at the dip, {split:.0f} cm-1 (report only)",
             f"{'band':8s} {'km/mol':>8s} {'Table 2 x 180':>13s} "
             f"{'rel. 1220':>9s} {'Table 2':>8s}"]
    for name, s, rel in rows:
        lines.append(f"{name:8s} {s * to_km:8.2f} {rel * S_REF:13.2f} "
                     f"{s / s1220:9.3f} {rel:8.4f}")
    total = integral(grid, sigma, 0, 4001)
    lines.append(f"total {total * to_km:.1f} km/mol = {total:.4e} cm/molecule")
    i = np.argmax(np.where((grid > 1200) & (grid < 1240), sigma, 0))
    lines.append(f"peak near 1220: {sigma[i]:.3e} cm2/molecule at "
                 f"{grid[i]:.0f} cm-1 (Majkowski 478 K, 0.5 cm-1 slit: "
                 f"17 atm-1 cm-1 = 1.11e-18)")
    lines.append(f"largest cross-section: {sigma.max():.3e} at "
                 f"{grid[np.argmax(sigma)]:.0f} cm-1")
    return "\n".join(lines)


def plot(grid, sigma, raw, path):
    nu, a_raw, a = raw
    fig, axs = plt.subplots(3, 1, figsize=(10, 10))
    axs[0].plot(nu, a_raw, color="0.6", lw=0.7, label="Fig. 2S as printed")
    axs[0].plot(nu, a, "k", lw=0.7, label="baseline removed, cleaned")
    axs[0].set_xlim(500, 4000)
    axs[0].set_ylabel("absorbance")
    axs[0].legend()
    for ax, (lo, hi) in zip(axs[1:], [(500, 1550), (2200, 3900)]):
        ax.plot(grid, sigma * 1e18, "k", lw=0.8)
        for _, (b0, b1), _ in BANDS:
            if b1 > lo and b0 < hi:
                ax.axvspan(b0, b1, color="C0", alpha=0.08)
        ax.set_xlim(lo, hi)
        ax.set_ylabel(r"$\sigma$ (10$^{-18}$ cm$^2$ molecule$^{-1}$)")
    axs[2].set_xlabel(r"wavenumber (cm$^{-1}$)")
    axs[1].set_title("H$_2$SO$_4$ vapour cross-section, 1 cm$^{-1}$ grid "
                     "(shaded: band windows)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--outdir", default=os.path.join(HERE, "outputs"))
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    grid, sigma, raw, q_found = build()
    np.savetxt(os.path.join(args.outdir, "h2so4_sigma_423K.txt"),
               np.c_[grid, sigma], fmt="%.1f %.6e",
               header="H2SO4 vapour cross-section from Hintze et al. (2003) "
                      "Fig. 2S, 423 K, used at all T and p\n"
                      "wavenumber_cm-1 sigma_cm2_per_molecule")
    text = check(grid, sigma, q_found)
    with open(os.path.join(args.outdir, "h2so4_sigma_check.txt"), "w") as f:
        f.write(text + "\n")
    plot(grid, sigma, raw, os.path.join(args.outdir, "h2so4_sigma.png"))
    print(text)


if __name__ == "__main__":
    main()
