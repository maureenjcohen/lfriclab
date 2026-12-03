"""CO2-CO2 CIA as Ccorr_k will see it, against VPCM's gap-free table.

Reads a HITRAN-format CIA file (the layout-fixed 2024 file) and evaluates it the
way SOCRATES calc_cia_abs_int does: at each wavenumber the blocks whose header
range covers it, sorted by temperature; linear in wavenumber within a block,
linear in temperature between blocks, held at the coldest or hottest block
outside their range; negative values set to zero. Compares band integrals and
temperature dependence with VPCM's CO2-CO2_2025.cia (1-7770 cm-1 at 1 cm-1,
100-800 K in 100 K steps, cm-1 amagat-2, taken linear in T here) in the regions
where the 2024 blocks overlap or end.

Usage: python3 -I cia_block_compare.py <HITRAN cia file> <VPCM cia file> <out .txt> <out .png>
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_L2 = 2.6867811e19 ** 2   # Loschmidt number squared: cm5 molecule-2 -> cm-1 amagat-2


def read_hitran_cia(path):
    blocks = []
    with open(path) as f:
        while True:
            head = f.readline()
            if not head:
                break
            x = head.split()
            wmin, wmax, n, t = float(x[1]), float(x[2]), int(x[3]), float(x[4])
            ref = x[-1]
            data = np.array([[float(v) for v in f.readline().split()[:2]] for _ in range(n)])
            blocks.append(dict(wmin=wmin, wmax=wmax, t=t, ref=ref,
                               nu=data[:, 0], k=np.maximum(data[:, 1], 0.0) * N_L2))
    return blocks


def socrates_cia(blocks, nu, t):
    """k(nu) at temperature t, cm-1 amagat-2, as calc_cia_abs_int evaluates it."""
    out = np.zeros_like(nu)
    for j, w in enumerate(nu):
        cov = sorted((b for b in blocks if b["wmin"] <= w <= b["wmax"]), key=lambda b: b["t"])
        if not cov:
            continue
        val = lambda b: np.interp(w, b["nu"], b["k"])
        if t <= cov[0]["t"]:
            out[j] = val(cov[0])
        elif t >= cov[-1]["t"]:
            out[j] = val(cov[-1])
        else:
            for a, b in zip(cov[:-1], cov[1:]):
                if a["t"] <= t <= b["t"]:
                    wb = (t - a["t"]) / (b["t"] - a["t"])
                    out[j] = (1 - wb) * val(a) + wb * val(b)
    return out


def read_vpcm(path):
    with open(path) as f:
        temps = [float(s) for s in f.readline().replace("T=", " ").split()]
        d = np.loadtxt(f)
    return np.array(temps), d[:, 0], d[:, 1:]


def vpcm_cia(vp, nu, t):
    temps, wn, k = vp
    t = min(max(t, temps[0]), temps[-1])
    kt = np.array([np.interp(t, temps, row) for row in k])
    return np.interp(nu, wn, kt)


def integral(nu, k):
    return float(np.sum(0.5 * (k[1:] + k[:-1]) * np.diff(nu)))


def main():
    hfile, vfile, out_txt, out_png = sys.argv[1:5]
    blocks = read_hitran_cia(hfile)
    vp = read_vpcm(vfile)
    lines = []
    p = lines.append
    p(f"# CO2-CO2 CIA: {hfile} as Ccorr_k evaluates it (S) against VPCM {vfile} (V)")
    p("# values in cm-1 amagat-2; integrals over the region in cm-2 amagat-2; V linear in T")
    p("# blocks: ref, T (K), range (cm-1)")
    for b in blocks:
        p(f"#   ref {b['ref']:>3} {b['t']:6.1f} K  {b['wmin']:9.3f}-{b['wmax']:9.3f}")

    temps = [200, 230, 260, 295, 298, 330, 360, 375, 400, 450, 500, 600, 735]
    regions = [
        ("3-4 um overlap, Tran 230-295 K + Baranov 298 K", 2850.9, 3175.6),
        ("3-4 um, Baranov 298 K only", 3175.8, 3249.5),
        ("3-4 um, ref 38 221-297 K", 2510.2, 2849.9),
        ("7 um core, ref 23 192-360 K + Terragni 375-500 K", 1150.1, 1799.9),
        ("7 um low edge, Terragni 375-500 K only", 1120.1, 1150.0),
        ("7 um high edge, ref 23 192-360 K only", 1800.0, 1849.9),
        ("far IR, ref 20 200-800 K", 1.0, 750.0),
        ("gap 750-1120 (no 2024 block)", 751.0, 1120.0),
        ("gap 1850-2510 (no 2024 block)", 1850.1, 2510.0),
        ("gap 3250-3995 (no 2024 block)", 3250.0, 3995.0),
    ]
    p("")
    p("# region integrals: S / V and ratio S/V at each T")
    for name, lo, hi in regions:
        nu = np.arange(lo, hi + 1e-9, 0.5)
        p(f"## {name}: {lo:g}-{hi:g} cm-1")
        p("#     T          S          V      S/V")
        for t in temps:
            s, v = integral(nu, socrates_cia(blocks, nu, t)), integral(nu, vpcm_cia(vp, nu, t))
            r = f"{s / v:8.3f}" if v > 0 else "     n/a"
            p(f"  {t:4d} {s:10.3e} {v:10.3e} {r}")

    # Tran et al. (2024) integrated band intensity of the Fermi doublet, relative to 295 K
    ibi = lambda t: 3.9136 + 4.73636 * np.exp(-(t - 206.0) / 51.4329)
    p("")
    p("# Tran (2024) IBI(T)/IBI(295 K), suggested for scaling bands other than the Fermi doublet")
    p("  " + "  ".join(f"{t}K:{ibi(t) / ibi(295):.3f}" for t in [230, 295, 400, 500, 600, 735]))

    # Source-to-source steps where the T interpolation crosses from one data set to another
    p("")
    p("# steps between adjacent blocks of different references, region integral ratio")
    def block_int(ref, t, lo, hi):
        b = [b for b in blocks if b["ref"] == ref and b["t"] == t][0]
        nu = np.arange(lo, hi + 1e-9, 0.5)
        return integral(nu, np.interp(nu, b["nu"], b["k"]))
    p(f"  7 um, Terragni 375 K / ref 23 360 K over 1150-1800: "
      f"{block_int('57', 375.0, 1150.1, 1799.9) / block_int('23', 360.0, 1150.1, 1799.9):.3f}")
    p(f"  7 um, Terragni 500 K / 475 K over 1150-1800: "
      f"{block_int('57', 500.0, 1150.1, 1799.9) / block_int('57', 475.0, 1150.1, 1799.9):.3f}")
    p(f"  3-4 um, Baranov 298 K / Tran 295 K over 2851-3175: "
      f"{block_int('39', 298.0, 2850.9, 3175.6) / block_int('49', 295.0, 2850.9, 3175.6):.3f}")

    with open(out_txt, "w") as f:
        f.write("\n".join(lines) + "\n")

    # Figure: spectra at three temperatures in the two regions, and region integrals vs T
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    tplot = [(260, "#1f77b4"), (500, "#ff7f0e"), (735, "#d62728")]
    for col, (lo, hi, title) in enumerate([(1080, 1900, "7 µm"), (2450, 3300, "3–4 µm")]):
        nu = np.arange(lo, hi, 0.5)
        a = ax[0, col]
        for t, c in tplot:
            a.plot(nu, socrates_cia(blocks, nu, t), c=c, lw=1.2, label=f"SOCRATES {t} K")
            a.plot(nu, vpcm_cia(vp, nu, t), c=c, lw=1, ls="--", label=f"VPCM {t} K")
        a.set_yscale("log")
        a.set_ylim(1e-10, None)
        a.set_xlabel("wavenumber (cm⁻¹)")
        a.set_ylabel("k (cm⁻¹ amagat⁻²)")
        a.set_title(f"{title}: 2024 file as Ccorr_k reads it (solid) vs VPCM 2025 (dashed)")
        a.legend(fontsize=7)
    tt = np.arange(150, 801, 10)
    for col, sel in enumerate([[3, 4, 5], [0, 1, 2]]):
        a = ax[1, col]
        for i, c in zip(sel, ["k", "tab:green", "tab:purple"]):
            name, lo, hi = regions[i]
            nu = np.arange(lo, hi + 1e-9, 1.0)
            s = [integral(nu, socrates_cia(blocks, nu, t)) for t in tt]
            v = [integral(nu, vpcm_cia(vp, nu, t)) for t in tt]
            a.plot(tt, s, c=c, label=f"SOCRATES {lo:g}–{hi:g}")
            a.plot(tt, v, c=c, ls="--", label=f"VPCM {lo:g}–{hi:g}")
        a.axvspan(700, 740, color="0.9")
        a.set_xlabel("T (K)  (shaded: Venus surface)")
        a.set_ylabel("region integral (cm⁻² amagat⁻²)")
        a.set_yscale("log")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)


if __name__ == "__main__":
    main()
