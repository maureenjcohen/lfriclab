"""Offline one-column evaluation of the Karyu et al. (2023) Venus cloud scheme.

Karyu, H., et al. (2023), Vertical-wind-induced cloud opacity variation in low
latitudes simulated by a Venus GCM, J. Geophys. Res. Planets 128, e2022JE007595.

On a Venus T(p) column it computes, for the LFRic implementation:
  1. the saturation mass mixing ratio of H2SO4 vapour (Karyu Eq. 4, pure acid)
     and where Karyu's initial H2SO4 vapour profile crosses it;
  2. the mass split of newly condensed cloud among modes 1, 2, 2', 3, from the
     Haus et al. (2015, PSS 117, 262) Table 1 number-density profiles (Eq. T1),
     held fixed above 68 km as in Karyu;
  3. the sedimentation speed of each mode (Karyu Eq. 5) with the slip
     constants of Kasten (1968), CO2 viscosity from Laesecke & Muzny (2017,
     J. Phys. Chem. Ref. Data 46, 013107, Eq. 4) and the kinetic mean free path,
     and its Courant number on the LFRic grid;
  4. chemical time scales of Karyu's reactions R1-R4 against the timestep,
     R1 with the subsolar O profile digitised from Karyu Fig. 1c;
  5. reference values for the Fortran unit tests.
Items 2 and 3 are computed for two mode sets: Karyu's (Table 2 sizes, 75 %
H2SO4 in every mode) and the WP2 spectral file's (larger medians for modes 2'
and 3, which are 95.6 % H2SO4).

Before any of this, three implementation checks are printed: the viscosity
correlation against the published check values, the mean free path against
Kasten's value for air, and the fall speed against Kasten's Table 1.

Usage: python3 venus_cloud_column.py [--atm FILE] [--o-profile FILE] [--savedir DIR]
  --atm        SOCRATES column file (default: venus_atm_obs_so2.raw in the
               SOCRATES fork's examples/venus_sw)
  --o-profile  O profile from digitise_karyu_fig1c.py
               (default data/karyu2023_fig1c_O.txt)
  --savedir  where the figure and the reference-value table go (default outputs)
"""
import argparse
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_ATM = os.path.expanduser(
    '~/repos/socrates/examples/venus_sw/venus_atm_obs_so2.raw')

# Physical constants (SI)
R_UNIV = 8.314462618        # J mol-1 K-1
K_B = 1.380649e-23          # J K-1
M_CO2 = 44.0095e-3          # kg mol-1
M_N2 = 28.0134e-3
M_H2O = 18.0153e-3
M_SO2 = 64.066e-3
M_CO = 28.0101e-3
M_H2SO4 = 98.079e-3
M_AIR_EARTH = 28.9647e-3

# Venus, as the SOCRATES column (planet.nml)
GRAV = 8.87                 # m s-2
R_GAS = 191.354             # J kg-1 K-1

# LFRic C24 Venus configuration: 60 uniform layers to 90 km, dt = 600 s
DZ_MODEL = 90.0e3 / 60
DT_MODEL = 600.0


# Kasten (1968) slip constants, valid with the kinetic mean free path
KASTEN_A, KASTEN_B, KASTEN_C = 1.249, 0.42, 0.87

MODE_NAMES = ['1', '2', "2'", '3']
SIGMA_G = np.array([1.56, 1.29, 1.23, 1.28])
SIZE_SETS = {
    'Karyu (2023)': np.array([0.30, 1.00, 1.26, 3.13]) * 1e-6,
    'WP2 spectral file': np.array([0.30, 1.00, 1.40, 3.65]) * 1e-6,
}
# H2SO4 mass fraction w and droplet density rho (kg m-3) of each mode. Karyu:
# 75 % acid everywhere, density at 15 C. WP2: the spectral file's acid
# fractions; 95.6 % acid at 302.5 K, the mean temperature of the mass of modes
# 2' and 3 in the Haus cloud (Vehkamaki et al. 2002, Eq. 10).
COMPOSITION = {
    'Karyu (2023)': (np.array([0.75, 0.75, 0.75, 0.75]),
                     np.array([1675.0, 1675.0, 1675.0, 1675.0])),
    'WP2 spectral file': (np.array([0.75, 0.75, 0.956, 0.956]),
                          np.array([1675.0, 1675.0, 1835.0, 1835.0])),
}

# Haus et al. (2015) Table 1: z_b, z_c, H_up, H_lo (km), N0 (cm-3)
HAUS = [(49.0, 16.0, 3.5, 1.0, 193.5),
        (65.0, 1.0, 3.5, 3.0, 100.0),
        (49.0, 11.0, 1.0, 0.1, 50.0),
        (49.0, 8.0, 1.0, 0.5, 14.0)]
SPLIT_FIXED_ABOVE_KM = 68.0

# Karyu Table 3 rate coefficients: cm6 s-1 (three-body), cm3 s-1 (two-body)
def k1(t):
    """SO2 + O + M -> SO3 + M."""
    return 5.0e-22 * t ** -3.0 * np.exp(-2400.0 / t)


def k2(t):
    """SO3 + H2O + H2O -> H2SO4 + H2O."""
    return 2.3e-43 * t * np.exp(6540.0 / t)


def k3(t):
    """H2SO4 + H2O -> SO3 + H2O + H2O."""
    return 7.0e-14 * np.exp(-5170.0 / t)


def k4(t):
    """SO3 + CO -> SO2 + CO2."""
    return 1.0e-11 * np.exp(-13000.0 / t)


# Laesecke & Muzny (2017) Table 2
LM_A = [1749.354893188350, -369.069300007128, 5423856.34887691,
        -2.21283852168356, -269503.247933569, 73145.021531826,
        5.34368649509278]

# Mode colours: categorical slots 1-4 of the reference palette, fixed order.
MODE_COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600']
REACTION_COLOURS = ['#c43b00', '#ee7fac', '#008a17', '#6a4ce2']
INK = '#1f1f1f'
INK_2 = '#6b6b6b'


def read_column(path):
    """Layer pressure (Pa), temperature (K) and gas mass mixing ratios from the
    first *PROFILE block, top of atmosphere first."""
    rows, head, in_block = [], None, False
    with open(path) as f:
        for line in f:
            s = line.split()
            if not s:
                continue
            if s[0] == '*PROFILE':
                if head is not None:
                    break
                in_block = True
                continue
            if s[0] == '*END':
                break
            if in_block and head is None:
                head = [h.split('(')[0] for h in s]
                continue
            rows.append([float(x) for x in s])
    data = np.array(rows)
    col = {name: data[:, i] for i, name in enumerate(head)}
    return col


def heights(p, t):
    """Height (m) of each layer, hydrostatic from the bottom layer at 0 m."""
    z = np.zeros_like(p)
    for i in range(len(p) - 2, -1, -1):
        t_mean = 0.5 * (t[i] + t[i + 1])
        z[i] = z[i + 1] + R_GAS * t_mean / GRAV * math.log(p[i + 1] / p[i])
    return z


def q_sat(p, t):
    """Saturation mass mixing ratio of H2SO4 vapour over pure acid (Karyu Eq. 4)."""
    t0 = 360.15
    ln_pa = (-11.695 + 10156.0 * (1.0 / t0 - 1.0 / t
             + 0.38 / 545.0 * (1.0 + np.log(t0 / t) - t0 / t)))
    return 101325.0 * M_H2SO4 / (p * M_CO2) * np.exp(ln_pa)


def eta_co2(t):
    """Zero-density viscosity of CO2 (Pa s), Laesecke & Muzny (2017) Eq. 4."""
    a = LM_A
    t3 = np.cbrt(t)
    den = (a[0] + a[1] * t ** (1.0 / 6.0) + a[2] * np.exp(a[3] * t3)
           + (a[4] + a[5] * t3) / np.exp(t3) + a[6] * np.sqrt(t))
    return 1.0055 * np.sqrt(t) / den * 1e-3


def eta_air_sutherland(t):
    """Viscosity of dry air (Pa s), Sutherland's law; used only in the checks."""
    return 1.716e-5 * (t / 273.15) ** 1.5 * (273.15 + 110.4) / (t + 110.4)


def mean_free_path(eta, p, t, molar_mass):
    """Kinetic mean free path (m): (eta / p) sqrt(pi R T / (2 M))."""
    return eta / p * np.sqrt(math.pi * R_UNIV * t / (2.0 * molar_mass))


def fall_speed(r, rho_p, eta, lam, grav=GRAV):
    """Karyu Eq. 5 / Kasten Eq. 3: Stokes speed with slip correction (m s-1)."""
    slip = 1.0 + lam / r * (KASTEN_A + KASTEN_B * np.exp(-KASTEN_C * r / lam))
    return 2.0 * rho_p * grav * r ** 2 / (9.0 * eta) * slip


def r_eff(r_g, sigma):
    """Effective radius of a log-normal distribution."""
    return r_g * np.exp(2.5 * np.log(sigma) ** 2)


def mean_mass(r_g, sigma, rho):
    """Mean droplet mass of a log-normal distribution (kg)."""
    return rho * 4.0 / 3.0 * math.pi * r_g ** 3 * np.exp(4.5 * np.log(sigma) ** 2)


def haus_number_density(z_km, j):
    """Haus Table 1 / Eq. T1 number density (cm-3), with the extra rules of
    the SOCRATES fork's mk_haus_cloud: modes 1 and 2 decay with a 2 km scale
    height above 80 km, and mode 1 with 5 km below 45 km (lower haze)."""
    zb, zc, hup, hlo, n0 = HAUS[j]
    ztop = zb + zc
    out = np.empty_like(z_km)
    for i, z in enumerate(z_km):
        if z > ztop:
            if j in (0, 1) and z > 80.0:
                out[i] = n0 * math.exp(-(80.0 - ztop) / hup - (z - 80.0) / 2.0)
            else:
                out[i] = n0 * math.exp(-(z - ztop) / hup)
        elif z >= zb:
            out[i] = n0
        elif j == 0 and z < 45.0:
            out[i] = n0 * math.exp(-(zb - 45.0) / hlo - (45.0 - z) / 5.0)
        else:
            out[i] = n0 * math.exp(-(zb - z) / hlo)
    return out


def mode_split(z_km, r_g, w_acid, rho):
    """Fraction f_j(z) of newly condensed H2SO4 going to each mode; rows are
    modes. Weighting each mode's droplet mass in the Haus cloud by its acid
    fraction makes the new droplet mass follow the Haus distribution when the
    modes differ in acid fraction."""
    z_eval = np.minimum(z_km, SPLIT_FIXED_ABOVE_KM)
    acid = np.array([haus_number_density(z_eval, j)
                     * mean_mass(r_g[j], SIGMA_G[j], rho[j]) * w_acid[j]
                     for j in range(4)])
    return acid / acid.sum(axis=0)


def checks():
    """Implementation checks against published values; returns report lines."""
    out = ['Implementation checks', '---------------------']
    for t, ref in [(100.0, 0.0053757), (2000.0, 0.066079), (10000.0, 0.17620)]:
        val = eta_co2(np.array(t)) * 1e3
        out.append(f'CO2 viscosity at {t:7.0f} K: {val:.5g} mPa s '
                   f'(Laesecke & Muzny Table 6: {ref}); '
                   f'difference {100 * (val / ref - 1):+.3f} %')
    t, p = 296.15, 101325.0
    lam = mean_free_path(eta_air_sutherland(t), p, t, M_AIR_EARTH)
    out.append(f'Mean free path of air at 760 mmHg, 23 C: {lam * 100:.3e} cm '
               f'(Kasten: 6.53e-6 cm); difference {100 * (lam / 6.53e-8 - 1):+.1f} %')
    # Kasten Table 1 (rho_p = 1000 kg m-3), reproduced with his conventions:
    # 1962 US Standard Atmosphere T and air density, rho * lambda =
    # 8.125e-9 g cm-2 (his Eq. 5), gravity falling off with height.
    for z, t, rho, ref in [(0, 288.15, 1.2250, 1.3188e-2),
                           (50, 270.65, 1.0269e-3, 1.6710)]:
        lam_k = 8.125e-9 / (rho * 1e-3) * 1e-2
        g_z = 9.80665 * (6356766.0 / (6356766.0 + z * 1e3)) ** 2
        w = fall_speed(1.0e-6, 1000.0, eta_air_sutherland(t), lam_k, grav=g_z)
        out.append(f'Fall speed, r = 1 um, {z:2d} km: {w * 100:.4e} cm s-1 '
                   f'(Kasten Table 1: {ref:.4e}); difference '
                   f'{100 * (w * 100 / ref - 1):+.2f} %')
    return out


def number_density_cm3(p, t):
    return p / (K_B * t) * 1e-6


def vmr(q, molar_mass, m_air):
    return q * m_air / molar_mass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--atm', default=DEFAULT_ATM)
    ap.add_argument('--o-profile', default=os.path.join('data', 'karyu2023_fig1c_O.txt'))
    ap.add_argument('--savedir', default='outputs')
    args = ap.parse_args()
    os.makedirs(args.savedir, exist_ok=True)

    col = read_column(args.atm)
    p, t = col['PRESS'], col['TEMP']
    z = heights(p, t)
    z_km = z / 1000.0
    m_air = 1.0 / (col['CO2'] / M_CO2 + col['N2'] / M_N2)

    report = checks() + ['']

    # 1. Saturation and Karyu's initial vapour profile (VMR 1e-5 at 46 km, 5 km)
    qs = q_sat(p, t)
    qs_vmr = vmr(qs, M_H2SO4, M_CO2)
    init_vmr = 1.0e-5 * np.exp(-0.5 * ((z_km - 46.0) / 5.0) ** 2)
    supersat = init_vmr > qs_vmr
    report.append('Saturation')
    report.append('----------')
    if supersat.any():
        report.append(f"Karyu's initial H2SO4 vapour exceeds saturation from "
                      f'{z_km[supersat].min():.1f} to {z_km[supersat].max():.1f} km '
                      '(it is capped at saturation there)')
    report.append('')

    # 2-3. Mode split, fall speed and Courant number for both size sets
    eta = eta_co2(t)
    lam = mean_free_path(eta, p, t, M_CO2)
    split, speed = {}, {}
    for name, r_g in SIZE_SETS.items():
        w_acid, rho = COMPOSITION[name]
        split[name] = mode_split(z_km, r_g, w_acid, rho)
        speed[name] = np.array([fall_speed(r_eff(r_g[j], SIGMA_G[j]), rho[j],
                                           eta, lam) for j in range(4)])
    report.append('Sedimentation')
    report.append('-------------')
    for name, w in speed.items():
        r_e = r_eff(SIZE_SETS[name], SIGMA_G)
        report.append(f'{name}: effective radii '
                      + ', '.join(f'{x * 1e6:.3f}' for x in r_e) + ' um')
        for j in range(4):
            in_cloud = (z_km > 47) & (z_km < 70)
            in_model = z_km <= 90.0
            courant = w[j][in_model] * DT_MODEL / DZ_MODEL
            cmax = courant.max()
            zmax = z_km[in_model][np.argmax(courant)]
            report.append(
                f'  mode {MODE_NAMES[j]:2s}: {w[j][in_cloud].min() * 86400:8.1f}-'
                f'{w[j][in_cloud].max() * 86400:8.1f} m/day in 47-70 km; '
                f'max Courant {cmax:.3g} at {zmax:.1f} km')
    report.append('')

    # 4. Chemical time scales
    n = number_density_cm3(p, t)
    n_h2o = n * vmr(col['H2O'], M_H2O, m_air)
    n_co = n * vmr(col['CO'], M_CO, m_air)
    # O is zero below the digitised curve, where Fig. 1c puts it under 1e-12.
    o_tab = np.loadtxt(args.o_profile)
    o_vmr = np.interp(z_km, o_tab[:, 0], 10.0 ** o_tab[:, 1], left=0.0)
    with np.errstate(divide='ignore'):
        tau_r1 = 1.0 / (k1(t) * n * o_vmr * n)
    tau = {
        'R1: SO2 + O + M at zenith angle 0, 1/(k1 [O][M])': tau_r1,
        'R2: SO3 hydration, 1/(k2 [H2O]^2)': 1.0 / (k2(t) * n_h2o ** 2),
        'R3: H2SO4 + H2O, 1/(k3 [H2O])': 1.0 / (k3(t) * n_h2o),
        'R4: SO3 + CO, 1/(k4 [CO])': 1.0 / (k4(t) * n_co),
    }
    report.append(f'Chemical time scales (dt = {DT_MODEL:.0f} s)')
    report.append('-----------------------------------')
    for name, tt in tau.items():
        short = tt < DT_MODEL
        rng = (f'shorter than dt from {z_km[short].min():.1f} to '
               f'{z_km[short].max():.1f} km' if short.any() else 'never shorter than dt')
        report.append(f'{name}: min {tt.min():.3g} s at {z_km[np.argmin(tt)]:.1f} km; {rng}')
    report.append('')

    # 5. Unit-test reference values at selected heights
    report.append('Reference values for unit tests (WP2 sizes and acid fractions)')
    report.append('--------------------------------------------------------------')
    report.append('  z(km)       p(Pa)     T(K)    q_sat(kg/kg)  eta(Pa s)   lambda(m)'
                  '   w_sed modes 1, 2, 2\', 3 (m/s)   f_j modes 1, 2, 2\', 3')
    for z_ref in (45.0, 50.0, 55.0, 60.0, 65.0, 70.0):
        i = int(np.argmin(np.abs(z_km - z_ref)))
        w = speed['WP2 spectral file'][:, i]
        f = split['WP2 spectral file'][:, i]
        report.append(f'  {z_km[i]:5.2f} {p[i]:11.5g} {t[i]:8.3f} {qs[i]:13.5e} '
                      f'{eta[i]:11.5e} {lam[i]:11.5e}  '
                      + ' '.join(f'{x:.4e}' for x in w) + '  '
                      + ' '.join(f'{x:.4f}' for x in f))

    text = '\n'.join(report)
    print(text)
    with open(os.path.join(args.savedir, 'venus_cloud_column.txt'), 'w') as fh:
        fh.write(text + '\n')

    plot(z_km, qs_vmr, init_vmr, split, speed, tau, args.savedir)


def style(ax, xlabel, title):
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_title(title, color=INK, loc='left', fontsize=10)
    ax.grid(True, color='#e6e6e6', linewidth=0.6)
    ax.tick_params(colors=INK_2, labelsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bdbdbd')


def plot(z_km, qs_vmr, init_vmr, split, speed, tau, savedir):
    fig, axs = plt.subplots(1, 5, figsize=(18, 6), sharey=True)
    lo, hi = 30.0, 90.0
    sel = (z_km >= lo) & (z_km <= hi)
    dashes = {'Karyu (2023)': (0, (4, 2)), 'WP2 spectral file': '-'}

    ax = axs[0]
    ax.semilogx(qs_vmr[sel], z_km[sel], color=INK, lw=2, label='Saturation (Eq. 4)')
    ax.semilogx(init_vmr[sel], z_km[sel], color=INK_2, lw=2, ls=(0, (4, 2)),
                label='Karyu initial vapour')
    ax.set_xlim(1e-14, 1e-3)
    ax.legend(fontsize=8, frameon=False)
    style(ax, 'H2SO4 volume mixing ratio', 'a  H2SO4 saturation')
    ax.set_ylabel('Height (km)', color=INK_2)

    ax = axs[1]
    for name, f in split.items():
        for j in range(4):
            ax.plot(f[j][sel], z_km[sel], color=MODE_COLOURS[j], lw=2, ls=dashes[name],
                    label=f'Mode {MODE_NAMES[j]}' if name == 'WP2 spectral file' else None)
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8, frameon=False, title='solid WP2, dashed Karyu',
              title_fontsize=8)
    style(ax, 'Fraction of condensed H2SO4', 'b  Mode split f_j')

    ax = axs[2]
    for name, w in speed.items():
        for j in range(4):
            ax.semilogx(w[j][sel] * 86400, z_km[sel], color=MODE_COLOURS[j], lw=2,
                        ls=dashes[name])
    style(ax, 'Fall speed (m per Earth day)', 'c  Sedimentation')

    ax = axs[3]
    for name, w in speed.items():
        for j in range(4):
            ax.semilogx(w[j][sel] * DT_MODEL / DZ_MODEL, z_km[sel],
                        color=MODE_COLOURS[j], lw=2, ls=dashes[name])
    ax.axvline(1.0, color=INK_2, lw=1)
    style(ax, f'Courant number (dt {DT_MODEL:.0f} s, dz {DZ_MODEL / 1e3:.1f} km)',
          'd  Fall-speed Courant number')

    ax = axs[4]
    for (name, tt), c in zip(tau.items(), REACTION_COLOURS):
        ax.semilogx(tt[sel], z_km[sel], color=c, lw=2, label=name.split(',')[0])
    ax.axvline(DT_MODEL, color=INK_2, lw=1)
    ax.text(DT_MODEL * 1.3, lo + 1, 'dt', color=INK_2, fontsize=8)
    ax.legend(fontsize=8, frameon=False)
    style(ax, 'Time scale (s)', 'e  Chemical time scales')

    axs[0].set_ylim(lo, hi)
    fig.tight_layout()
    path = os.path.join(savedir, 'venus_cloud_column.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print('Figure:', path)


if __name__ == '__main__':
    main()
