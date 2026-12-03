"""Deep CIA screen: how much do the gaps and temperature limits of the CO2-CO2 CIA data
matter below the cloud, 4 bar to the surface? Monochromatic line-by-line, 10-10000 cm-1.

Background opacity: HITRAN2020 CO2 (Perrin & Hartmann chi, 100 cm-1 cut, below 3703.7 cm-1;
Bezard chi, 250 cm-1 cut, renormalised per line, above it), SO2 (CO2-broadened, 25 cm-1),
H2O (gamma_air x 1.5, 25 cm-1), and the planned custom CIA file: HITRAN 2024 CO2-CO2 without
Tran's 3995-4500 cm-1 blocks, plus three constant window blocks. CIA is interpolated in T
across every block covering a wavenumber and held at the nearest tabulated T outside them,
as Ccorr_k does.

Metric: in an opaque slab the radiative diffusion flux is proportional to
D = sum over nu of (dB/dT) / tau. Each CIA case changes only the CIA optical depth.

Usage: python3 -I cia_deep_screen.py <hitran_dir> <parsum.dat> <CO2-CO2 cia> <profile .raw>
                  <VPCM CO2-CO2_2025.cia> <LMD H2O-CO2_2022.cia> [nproc]
"""
import sys
from multiprocessing import Pool
import numpy as np

hdir, parsum_f, cia_f, prof_f, vpcm_f, h2oco2_f = sys.argv[1:7]
NPROC = int(sys.argv[7]) if len(sys.argv) > 7 else 8
# Optional: --hitemp <filtered HITEMP .par> <lo> <hi> replaces HITRAN CO2 lines in [lo, hi).
HITEMP = None
if "--hitemp" in sys.argv:
    _i = sys.argv.index("--hitemp")
    HITEMP = (sys.argv[_i + 1], float(sys.argv[_i + 2]), float(sys.argv[_i + 3]))
    NPROC = int(sys.argv[7]) if len(sys.argv) > 7 and _i != 7 else 8
# Optional: --tran <dir of Tran et al. 2024 shape coefficient files> adds two cases with the
# 3-4 um HITRAN blocks replaced by Tran's empirical model.
TRAN_DIR = sys.argv[sys.argv.index("--tran") + 1] if "--tran" in sys.argv else None

C2 = 1.4387769
KB = 1.380649e-23
AMU = 1.66053907e-27
G = 8.87
M_AIR = 43.4
LOSCHMIDT = 2.6867811e19        # cm-3 per amagat
NU0, NU1, DNU = 10.0, 10000.0, 0.05
nu = np.arange(NU0, NU1 + DNU / 2, DNU)
NU_BZ = 10000.0 / 2.7           # LW bands 1-86 (Bezard chi) start here
CUT_PH, CUT_BZ, CUT_OTHER = 100.0, 250.0, 25.0

# --- profile (mass mixing ratios -> vmr) ---
_raw = [l.split() for l in open(prof_f) if l[:1] not in "*P"]
_raw = np.array([[float(x) for x in r[:5]] for r in _raw if len(r) >= 5])
_o = np.argsort(_raw[:, 0])
P_PROF, T_PROF = _raw[_o, 0], _raw[_o, 1]
X_PROF = {"co2": _raw[_o, 2] * M_AIR / 44.01, "h2o": _raw[_o, 3] * M_AIR / 18.02,
          "so2": _raw[_o, 4] * M_AIR / 64.07}
def prof(p, what):
    arr = T_PROF if what == "t" else X_PROF[what]
    return np.interp(np.log(p), np.log(P_PROF), arr)

def make_layers(p_top, p_bot, n):
    edges = np.exp(np.linspace(np.log(p_top), np.log(p_bot), n + 1))
    out = []
    for pt, pb in zip(edges[:-1], edges[1:]):
        p = np.sqrt(pt * pb)
        t = float(prof(p, "t"))
        out.append(dict(p=p, t=t, ncol=(pb - pt) / (M_AIR * AMU * G) * 1e-4,
                        dz=KB * t / (M_AIR * AMU * G) * np.log(pb / pt) * 100.0,
                        x={g: float(prof(p, g)) for g in X_PROF}))
    return out

P_SURF = P_PROF[-1]
SLABS = [("B 2.04-3.97 bar (check against the first screen)", 2.04e5, 3.97e5, 2),
         ("C 3.97-10 bar", 3.97e5, 1.0e6, 3),
         ("D 10-25 bar", 1.0e6, 2.5e6, 3),
         ("E 25-50 bar", 2.5e6, 5.0e6, 3),
         ("F 50 bar-surface", 5.0e6, P_SURF, 3)]

# --- partition sums: per-isotopologue Q(296)/Q(T) ---
_hdr = open(parsum_f).readline().split()
_rows = []
with open(parsum_f) as _f:
    next(_f)
    for _l in _f:
        _w = _l.split()
        if float(_w[0]) > 1000:
            break
        _rows.append([float(x) for x in _w[:60]])
_tab = np.array(_rows)
ISO = {"co2": dict(zip("1234567890", ["CO2_7", "CO2_8", "CO2_9", "CO2_10", "CO2_11", "CO2_12",
                                      "CO2_13", "CO2_14", "CO2_121", "CO2_15"])),
       "h2o": dict(zip("1234567", ["H2O_1", "H2O_2", "H2O_3", "H2O_4", "H2O_5", "H2O_6",
                                   "H2O_129"])),
       "so2": dict(zip("1234", ["SO2_42", "SO2_43", "SO2_137", "SO2_138"]))}
def qratio(col, t):
    j = _hdr.index(col)
    return np.interp(296.0, _tab[:, 0], _tab[:, j]) / np.interp(t, _tab[:, 0], _tab[:, j])

def read_lines(path, gas, offset, smin, lo, hi, width="air"):
    """Fixed-width HITRAN records; offset 0 for .par, 3 for .par_co2. Returns
    nu, S296, gamma, E", n, isotopologue column name. width: "air" or "self" in a .par
    file; a .par_co2 file gives the CO2-broadened width."""
    rows, iso = [], []
    with open(path) as f:
        for l in f:
            o = offset
            v = float(l[3 + o:15 + o])
            if v < lo or v > hi:
                continue
            code = l[2 + o]
            if code not in ISO[gas]:
                continue
            s = float(l[15 + o:25 + o])
            if s < smin:
                continue
            if offset == 0:
                ga = float(l[40:45]) if width == "self" else float(l[35:40])
                e, n = float(l[45:55]), float(l[55:59])
            else:
                ga, e, n = float(l[38:44]), float(l[49:59]), float(l[59:65])
            rows.append((v, s, ga, e, n))
            iso.append(ISO[gas][code])
    return np.array(rows), np.array(iso)

def chi_ph(d, t):
    """Perrin & Hartmann (1989) self-broadened chi, as SOCRATES ip_lpc_co2_ph1989."""
    tc = min(800.0, max(190.0, t))
    b1 = 0.0888 - 0.16 * np.exp(-0.0041 * tc)
    b2 = 0.0526 * np.exp(-0.00152 * tc)
    b3 = 0.0232
    d = np.abs(d)
    c = np.ones_like(d)
    m = (d >= 3) & (d < 30); c[m] = np.exp(-b1 * (d[m] - 3))
    m = (d >= 30) & (d < 120); c[m] = np.exp(-b1 * 27 - b2 * (d[m] - 30))
    m = d >= 120; c[m] = np.exp(-b1 * 27 - b2 * 90 - b3 * (d[m] - 120))
    return c

def chi_bz(d):
    """Bezard et al. (2011) chi, as used for LW bands 1-86."""
    d = np.abs(d); c = np.zeros_like(d)
    c[d < 3] = 1
    m = (d >= 3) & (d < 20); c[m] = 1.2214 * np.exp(-d[m] / 15)
    m = (d >= 20) & (d < 120); c[m] = 0.3477 * np.exp(-d[m] / 260)
    m = (d >= 120) & (d < 250); c[m] = 0.7276 * np.exp(-d[m] / 100)
    return c

def bz_norm_table():
    """Unit area of the chi-weighted Lorentzian within the cut-off, as a function of gamma."""
    gs =np.exp(np.linspace(np.log(1e-3), np.log(50.0), 200))
    norms = []
    for g in gs:
        th = np.linspace(-np.arctan(CUT_BZ / g), np.arctan(CUT_BZ / g), 200001)
        d = g * np.tan(th)
        norms.append(1.0 / (np.trapezoid(chi_bz(d), th) / np.pi))
    return gs, np.array(norms)

def k_lines(L, iso, t, p_atm, gscale, cut, chi, nu_lo, nu_hi):
    """Absorption coefficient per molecule (cm2) on nu where nu_lo <= nu < nu_hi."""
    v, s, ga, e, n = L.T
    q = np.empty_like(v)
    for col in np.unique(iso):
        q[iso == col] = qratio(col, t)
    st = (s * q * np.exp(-C2 * e * (1 / t - 1 / 296.0))
          * (1 - np.exp(-C2 * v / t)) / (1 - np.exp(-C2 * v / 296.0)))
    gam = ga * gscale * p_atm * (296.0 / t) ** n
    i0 = int(np.searchsorted(nu, nu_lo)); i1 = int(np.searchsorted(nu, nu_hi))
    nwin = int(round(cut / DNU))
    offs = np.arange(-nwin, nwin + 1) * DNU
    if chi == "ph":
        ctab = chi_ph(offs, t); norm = np.ones_like(v)
    elif chi == "bz":
        ctab = chi_bz(offs); gs, ns = BZ_NORM
        norm = np.interp(np.log(gam), np.log(gs), ns)
    else:
        ctab = np.ones_like(offs); norm = np.ones_like(v)
    k = np.zeros(i1 - i0)
    for vi, si, gi, ni in zip(v, st, gam, norm):
        c = int(round((vi - NU0) / DNU))
        a, b = max(c - nwin, i0), min(c + nwin + 1, i1)
        if a >= b:
            continue
        d = nu[a:b] - vi
        k[a - i0:b - i0] += si * ni * gi / np.pi / (d * d + gi * gi) * ctab[a - c + nwin:b - c + nwin]
    out = np.zeros_like(nu); out[i0:i1] = k
    return out

# --- CIA ---
CUSTOM = [(7400.0, 10000.0, 0.7e-9), (5200.0, 6300.0, 6e-9), (3995.0, 4600.0, 2.5e-8)]  # cm-1 amagat-2

def read_cia(path):
    blocks = []
    lines = open(path).readlines()
    i = 0
    while i < len(lines):
        h = lines[i].split()
        lo, hi, npt, tk, ref = float(h[1]), float(h[2]), int(h[3]), float(h[4]), h[-1]
        d = np.array([[float(x) for x in lines[i + 1 + j].split()[:2]] for j in range(npt)])
        if not (abs(lo - 3995.3) < 1.0 and ref == "49"):       # Tran's 2.3 um blocks out
            blocks.append(dict(lo=lo, hi=hi, t=tk, ref=ref, d=d))
        i += npt + 1
    return blocks

def cia_grid(blocks):
    """Each block on the model grid (cm5 molecule-2), its coverage mask and T."""
    vals = np.zeros((len(blocks), nu.size)); cov = np.zeros((len(blocks), nu.size), bool)
    for j, b in enumerate(blocks):
        m = (nu >= b["lo"]) & (nu <= b["hi"])
        cov[j] = m
        vals[j, m] = np.maximum(np.interp(nu[m], b["d"][:, 0], b["d"][:, 1]), 0.0)
    return vals, cov, np.array([b["t"] for b in blocks])

def k_cia_ccorrk(vals, cov, tb, t):
    """Linear in T between covering blocks; nearest covering block outside their range."""
    big = 1e9
    tlo = np.where(cov & (tb[:, None] <= t), tb[:, None], -big)
    thi = np.where(cov & (tb[:, None] >= t), tb[:, None], big)
    jlo = np.argmax(tlo, axis=0); jhi = np.argmin(thi, axis=0)
    has_lo = tlo[jlo, np.arange(nu.size)] > -big
    has_hi = thi[jhi, np.arange(nu.size)] < big
    ylo = vals[jlo, np.arange(nu.size)]; yhi = vals[jhi, np.arange(nu.size)]
    Tlo = tb[jlo]; Thi = tb[jhi]
    w = np.where(has_lo & has_hi & (Thi > Tlo), (t - Tlo) / np.where(Thi > Tlo, Thi - Tlo, 1), 0.0)
    k = np.where(has_lo & has_hi, (1 - w) * ylo + w * yhi, np.where(has_lo, ylo, np.where(has_hi, yhi, 0.0)))
    tmax = np.where(cov, tb[:, None], -big).max(axis=0)
    return k, tmax

def custom_k():
    k = np.zeros_like(nu); m_all = np.zeros(nu.size, bool)
    for lo, hi, val in CUSTOM:
        m = (nu >= lo) & (nu <= hi)
        k[m] = val / LOSCHMIDT ** 2; m_all |= m
    return k, m_all

def ibi(t):
    """Tran et al. (2024) integrated band intensity of the Fermi doublet."""
    return 1e-3 * (3.9136 + 4.73636 * np.exp(-(t - 206.0) / 51.4329))

def read_table(path):
    """VPCM/LMD continuum table: header of temperatures, then nu and one column per T,
    cm-1 amagat-2."""
    h = open(path).readline().replace("T=", " ").split()
    temps = np.array([float(x) for x in h])
    d = np.loadtxt(path, skiprows=1)
    return temps, d[:, 0], d[:, 1:]

def table_k(tab, t):
    temps, tn, tv = tab
    tc = min(max(t, temps[0]), temps[-1])
    j = min(max(int(np.searchsorted(temps, tc)), 1), len(temps) - 1)
    w = (tc - temps[j - 1]) / (temps[j] - temps[j - 1])
    col = (1 - w) * tv[:, j - 1] + w * tv[:, j]
    return np.interp(nu, tn, col, left=0, right=0)

# Tran et al. (2024) empirical model of the 3-4 um bands: Eq. (2) with the Eq. (3) band shapes.
# (centre cm-1, IBI at 295 K in cm-2 amagat-2, shape file): two Fermi triad bands with dimer
# signatures, and the 0111I band without.
TRAN_BANDS = [(2670.0, 8.15e-5, "CIA_dimer_shape_coeff.dat"),
              (2796.0, 1.88e-5, "CIA_dimer_shape_coeff.dat"),
              (3014.0, 2.27e-4, "CIA_shape_coeff.dat")]

def tran_shape(coef, t):
    """phi(sigma - sigma0, T) = exp(a1 + a2 x + a3 x^2 + a4 x^3), x = T / 296 K."""
    x = t / 296.0
    return coef[:, 0], np.exp(coef[:, 1] + coef[:, 2] * x + coef[:, 3] * x ** 2 + coef[:, 4] * x ** 3)

def tran_model_k(t, decay, coef_dir):
    """Sum of the three 3-4 um bands, cm5 molecule-2. decay: IBI scaled by the Fermi-doublet
    IBI(T) ratio to 295 K; otherwise held at its 295 K value."""
    k = np.zeros_like(nu)
    for s0, ibi295, fname in TRAN_BANDS:
        dsig, phi = tran_shape(np.loadtxt(f"{coef_dir}/{fname}"), t)
        sig = s0 + dsig
        w = sig * (1 - np.exp(-C2 * sig / t)) * phi
        area = np.trapezoid(w, sig)
        strength = ibi295 * (ibi(t) / ibi(295.0) if decay else 1.0)
        k += strength * np.interp(nu, sig, w / area, left=0, right=0)
    return k / LOSCHMIDT ** 2

def is_34um(b):
    """HITRAN 2024 blocks covering 2510-3250 cm-1: refs 38, 39 and Tran's ref 49 there."""
    return 2500.0 <= b["lo"] < 2900.0

GAPS = [(750.0, 1120.0), (1850.0, 2510.0), (3250.0, 3995.0)]

def bridge(k, lo, hi):
    """Log-linear across [lo, hi] from the mean of 10 cm-1 of data at each edge."""
    kl = np.mean(k[(nu >= lo - 10) & (nu < lo)]); kr = np.mean(k[(nu > hi) & (nu <= hi + 10)])
    kl, kr = max(kl, 1e-60), max(kr, 1e-60)
    m = (nu >= lo) & (nu <= hi)
    f = (nu[m] - lo) / (hi - lo)
    out = k.copy(); out[m] = np.maximum(k[m], np.exp((1 - f) * np.log(kl) + f * np.log(kr)))
    return out

# --- per-layer worker ---
def layer_work(L):
    t, p_atm = L["t"], L["p"] / 101325.0
    ncol = L["ncol"]
    tco2 = (np.where(nu < NU_BZ,
                     k_lines(CO2L, CO2I, t, p_atm, 1.0, CUT_PH, "ph", NU0, NU_BZ),
                     k_lines(CO2L, CO2I, t, p_atm, 1.0, CUT_BZ, "bz", NU_BZ, NU1 + DNU))
            * ncol * L["x"]["co2"])
    tso2 = k_lines(SO2L, SO2I, t, p_atm, 1.0, CUT_OTHER, None, NU0, NU1 + DNU) * ncol * L["x"]["so2"]
    th2o = k_lines(H2OL, H2OI, t, p_atm, 1.5, CUT_OTHER, None, NU0, NU1 + DNU) * ncol * L["x"]["h2o"]

    n_co2 = L["x"]["co2"] * L["p"] / (KB * t) * 1e-6          # cm-3
    n_h2o = L["x"]["h2o"] * L["p"] / (KB * t) * 1e-6
    to_tau = n_co2 ** 2 * L["dz"]
    kc_file, tmax = k_cia_ccorrk(CIA_V, CIA_C, CIA_T, t)
    kcus, mcus = custom_k()
    base = np.where(mcus, kcus, kc_file)

    hot = base.copy()
    m = (~mcus) & (nu >= 1000) & (tmax > 0) & (t > tmax)
    hot[m] *= ibi(t) / ibi(tmax[m])

    vpcm = table_k(VPCM, t) / LOSCHMIDT ** 2
    vpcm_below = np.where(mcus | (nu >= 3995), base, vpcm)

    no_bar = np.where(mcus, kcus, k_cia_ccorrk(CIA_V[~BARANOV], CIA_C[~BARANOV], CIA_T[~BARANOV], t)[0])

    bridged = base.copy()
    for lo, hi in GAPS:
        bridged = bridge(bridged, lo, hi)

    if TRAN_DIR:
        k_no34 = k_cia_ccorrk(CIA_V[~M34], CIA_C[~M34], CIA_T[~M34], t)[0]
        tran_decay = np.where(mcus, kcus, k_no34 + tran_model_k(t, True, TRAN_DIR))
        tran_const = np.where(mcus, kcus, k_no34 + tran_model_k(t, False, TRAN_DIR))

    cases = {"base": base, "CIA x1.2": base * 1.2, "hot decay (Tran IBI)": hot,
             "VPCM 2025 below 3995": vpcm_below, "no Baranov 298 K block": no_bar,
             "gaps bridged": bridged}
    if TRAN_DIR:
        cases["Tran model 3-4 um, IBI(T)"] = tran_decay
        cases["Tran model 3-4 um, IBI const"] = tran_const
    tcia = {c: k * to_tau for c, k in cases.items()}
    # LMD H2O-CO2 continuum: cm-1 amagat-2 x amagat(H2O) x amagat(CO2) x path
    th2oco2 = table_k(H2OCO2, t) * (n_h2o / LOSCHMIDT) * (n_co2 / LOSCHMIDT) * L["dz"]
    vp_gap = {f"{lo:.0f}-{hi:.0f}": float(np.median(vpcm[(nu >= lo) & (nu < hi)]) * LOSCHMIDT ** 2)
              for lo, hi in GAPS}
    return dict(co2=tco2, so2=tso2, h2o=th2o, cia=tcia, h2oco2=th2oco2, vp_gap=vp_gap)

def dbdt(t):
    x = C2 * nu / t
    return nu ** 4 * np.exp(x) / np.expm1(x) ** 2 / t ** 2

RANGES = [(10, 250, "far IR"), (250, 500, ""), (500, 750, "15 um band"),
          (750, 1120, "CIA gap"), (1120, 1340, ""), (1340, 1480, "7 um CIA"),
          (1480, 1600, ""), (1600, 1850, ""), (1850, 2510, "CIA gap"),
          (2510, 2850, ""), (2850, 3250, "3-4 um, Baranov/Tran"), (3250, 3995, "CIA gap"),
          (3995, 4600, "2.3 um window"), (4600, 5200, ""), (5200, 6300, "1.74 um window"),
          (6300, 7400, ""), (7400, 10000, "1.0-1.3 um windows")]

if __name__ == "__main__":
    BZ_NORM = bz_norm_table()
    CO2L, CO2I = read_lines(f"{hdir}/HITRAN2020_CO2.par", "co2", 0, 1e-30, 0.0, NU1 + CUT_BZ, "self")
    if HITEMP:
        hf, hlo, hhi = HITEMP
        keep = (CO2L[:, 0] < hlo) | (CO2L[:, 0] >= hhi)
        HL, HI = read_lines(hf, "co2", 0, 0.0, hlo, hhi, "self")
        CO2L = np.vstack([CO2L[keep], HL]); CO2I = np.concatenate([CO2I[keep], HI])
        print(f"CO2 lines in {hlo}-{hhi} cm-1 from HITEMP: {len(HL)} (replacing {np.sum(~keep)} HITRAN lines)")
    SO2L, SO2I = read_lines(f"{hdir}/HITRAN2020_SO2.par_co2", "so2", 3, 1e-28, 0.0, NU1 + CUT_OTHER)
    H2OL, H2OI = read_lines(f"{hdir}/HITRAN2020_H2O.par", "h2o", 0, 1e-30, 0.0, NU1 + CUT_OTHER)
    blocks = read_cia(cia_f)
    CIA_V, CIA_C, CIA_T = cia_grid(blocks)
    BARANOV = np.array([b["ref"] == "39" for b in blocks])
    M34 = np.array([is_34um(b) for b in blocks])
    VPCM = read_table(vpcm_f)
    H2OCO2 = read_table(h2oco2_f)
    print(f"grid {NU0}-{NU1} cm-1 at {DNU}; lines: CO2 {len(CO2L)}, SO2 {len(SO2L)}, H2O {len(H2OL)}; "
          f"CIA blocks kept {len(blocks)} (+3 custom window blocks)")

    all_layers = [(s, make_layers(pt, pb, n)) for s, pt, pb, n in SLABS]
    flat = [L for _, ls in all_layers for L in ls]
    with Pool(NPROC) as pool:
        res = pool.map(layer_work, flat)
    k = 0
    for _, ls in all_layers:
        for L in ls:
            L.update(res[k]); k += 1

    print("\nVPCM CO2-CO2_2025 median in the HITRAN gaps (cm5 molecule-2, last layer): "
          + ", ".join(f"{g}: {v:.2g}" for g, v in res[-1]["vp_gap"].items()))
    cases = list(flat[0]["cia"].keys())
    for sname, ls in all_layers:
        tmean = np.mean([L["t"] for L in ls])
        print(f"\n===== Slab {sname}: T {ls[0]['t']:.0f}-{ls[-1]['t']:.0f} K (mean {tmean:.0f}), "
              f"column {sum(L['ncol'] for L in ls):.2e} cm-2, "
              f"thickness {sum(L['dz'] for L in ls)/1e5:.1f} km")
        for L in ls:
            print(f"  layer p={L['p']/1e5:6.2f} bar T={L['t']:.0f} K dz={L['dz']/1e5:.2f} km "
                  f"x_co2={L['x']['co2']:.3f} x_h2o={L['x']['h2o']*1e6:.0f} ppm x_so2={L['x']['so2']*1e6:.0f} ppm")
        lines = sum(L["co2"] + L["so2"] + L["h2o"] for L in ls)
        tau = {c: lines + sum(L["cia"][c] for L in ls) for c in cases}
        parts = {"co2": sum(L["co2"] for L in ls), "so2": sum(L["so2"] for L in ls),
                 "h2o": sum(L["h2o"] for L in ls), "cia": sum(L["cia"]["base"] for L in ls),
                 "h2o-co2": sum(L["h2oco2"] for L in ls)}
        tau["+ LMD H2O-CO2 continuum"] = tau["base"] + parts["h2o-co2"]
        w = dbdt(tmean)
        D = {c: w / tau[c] for c in tau}
        Dtot = {c: D[c].sum() for c in D}
        print(f"  fraction of grid with tau < 1: {np.mean(tau['base'] < 1):.4f}, < 10: {np.mean(tau['base'] < 10):.4f}")
        print("  change in total D: " + ", ".join(f"{c}: {Dtot[c]/Dtot['base']-1:+.1%}" for c in D if c != "base"))
        print(f"  {'range cm-1':>11} {'um':>11} {'share':>6} | median tau: co2 so2 h2o cia (h2o-co2) | "
              "share-weighted change in total D per case")
        hdr = " ".join(f"[{c}]" for c in D if c != "base")
        print(f"  {'':>11} {'':>11} {'':>6} | {'':39} | {hdr}")
        for lo, hi, lab in RANGES:
            m = (nu >= lo) & (nu < hi)
            share = D["base"][m].sum() / Dtot["base"]
            med = " ".join(f"{np.median(parts[g][m]):.2g}" for g in ("co2", "so2", "h2o", "cia"))
            ch = " ".join(f"{(D[c][m].sum() - D['base'][m].sum()) / Dtot['base']:+.2%}" for c in D if c != "base")
            print(f"  {lo:5.0f}-{hi:<5.0f} {1e4/hi:5.2f}-{1e4/lo:<5.1f} {share:6.3f} | {med} "
                  f"({np.median(parts['h2o-co2'][m]):.2g}) | {ch}  {lab}")
