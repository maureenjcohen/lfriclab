#!/usr/bin/env python3
"""Compares SOCRATES Venus longwave column runs with published values.

Each RUN is a directory written by run_column_lw_venus (SOCRATES fork,
examples/venus_sw), holding the column output per band as CDL text
(new.uflx, new.dflx, new.nflx, new.hrts, new.t, new.tl). Several runs, e.g.
two spectral files or two option settings on the same inputs, are drawn
together.

Altitudes come from hydrostatic balance on the column's own temperatures,
with the gas constant and gravity of the column's planet.nml. Heating rates
are rescaled from the constant heat capacity of planet.nml to the Venus
power law c_p(T) = 1000 (T / 460)^0.35 J kg-1 K-1, which the published
cooling rates also use in some form.

Figures (published values from venus_lw_obs.py). Those marked "scan" draw
the model over the page of the publication, rendered from the PDF given:
  lw_val_pioneer.png   net upward flux, 0-70 km, over Moroz et al. (1985)
                       Fig. 6-14: Pioneer Venus probe measurements (scan,
                       --vira-pdf).
  lw_val_haus_flux.png net downward flux, 0-100 km, over Haus et al. (2015)
                       Fig. 21A, global mean (scan, --haus-pdf).
  lw_val_haus_cool.png heating rate, 40-100 km, over Haus et al. (2015)
                       Fig. 23, global-mean cooling (scan, --haus-pdf).
  lw_val_upper.png     net upward flux and cooling rate against pressure,
                       1e-5 to 0.1 bar, with Schofield and Taylor (Moroz et
                       al. 1985, Table 6-9) and, with --vpcm, the Venus PCM
                       global-mean net LW flux in its own climate.
  lw_val_tb.png        brightness temperature of the outgoing flux in each
                       band, with the ranges of Moroz et al. (1985) Table
                       6-2. A flux-equivalent temperature is a disk-type
                       average; nadir values are a few K warmer by limb
                       darkening.
  lw_val_venera15.png  the same brightness temperatures against wavenumber,
                       over Zasova et al. (2006) Fig. 1a: Venera-15 Fourier
                       spectrometer averages (scan, --zasova-pdf).
With --spectral-file (one per run) and --venus-sw:
  lw_val_cloud.png     total cloud optical depth (absorption plus
                       scattering) per band, and the altitude where the
                       depth accumulated from the top reaches 1, against
                       Haus et al. (2016) Table 2 for the same cloud model.
                       The cloud profiles are the mk_haus_cloud files in
                       the --venus-sw directory (SOCRATES fork,
                       examples/venus_sw), with the suffix of the run's
                       atmosphere (run_settings.txt) when it is not obs.

Printed: outgoing flux against 157 +/- 6 W m-2, and the net upward flux at
the surface and at fixed altitudes.

Usage:
  lw_column_validation.py RUN [RUN ...] [--label NAME ...]
      [--vira-pdf PDF] [--haus-pdf PDF] [--zasova-pdf PDF] [--vpcm XINS_NC]
      [--spectral-file FILE ...] [--venus-sw DIR]
      [--savedir DIR] [--suffix TEXT]
--vira-pdf is the Moroz et al. (1985) chapter, --haus-pdf Haus et al.
(2015), --zasova-pdf Zasova et al. (2006), --vpcm a Venus PCM output file with LWnet, topl, pres and aire.
Needs numpy, matplotlib and pdftoppm (poppler) for the scans; netCDF4 for
--vpcm.
"""
import argparse
import os
import subprocess
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

import venus_lw_obs as obs
from sw_column_validation import (CLOUD_SLOTS, TRAPZ, cloud_top, default_savedir,
                                  heights, read_cdl, read_spectral_aerosols)

# planet.nml of the column runs.
CP_NML = 846.0      # J kg-1 K-1
GRAV = 8.87         # m s-2

# Venus heat capacity law of the model (variable_cp_mod).
CP_REF, CP_T0, CP_EXP = 1000.0, 460.0, 0.35

# Planck function constants (SI).
H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZ = 1.380649e-23

# Altitudes (km) at which the net flux is printed.
REPORT_Z = [0.0, 14.0, 30.0, 48.0, 55.0, 60.0, 65.0, 70.0, 80.0, 100.0]

STYLES = ['-', '--', ':', '-.']
COLOURS = ['tab:blue', 'tab:orange', 'tab:green', 'tab:purple']

FIGURE_SUFFIX = ''


class Run:
    """One column run: per-band fluxes on levels, heating on layers."""

    def __init__(self, directory, label):
        self.label = label
        for ext in ('uflx', 'dflx', 'nflx', 'hrts'):
            cdl = read_cdl(os.path.join(directory, 'new.' + ext))
            n_band = len(cdl['channel'])
            setattr(self, ext, cdl[ext].reshape(n_band, -1))
            setattr(self, ext + '_p', cdl['plev'])
            self.wl = np.column_stack([cdl['wl_short'], cdl['wl_long']])
        self.cloud_suffix = ''
        settings = os.path.join(directory, 'run_settings.txt')
        if os.path.exists(settings):
            for line in open(settings):
                f = line.split()
                if len(f) == 2 and f[0] == 'atmosphere':
                    atm = f[1].replace('venus_atm_', '').replace('_so2.raw', '')
                    if atm != 'obs':
                        self.cloud_suffix = '_' + atm
        self.t = read_cdl(os.path.join(directory, 'new.t'))['t']
        self.tl = read_cdl(os.path.join(directory, 'new.tl'))['tl']
        self.p_lev = self.nflx_p
        self.p_lay = self.hrts_p
        if self.p_lev[0] > self.p_lev[-1]:
            raise SystemExit('%s: levels are not ordered top first'
                             % directory)
        self.z_lev, self.z_lay = heights(self.p_lev, self.p_lay, self.t)

    def total(self, ext):
        return getattr(self, ext).sum(axis=0)

    def net_up(self):
        """Net upward flux (W m-2) on levels."""
        return -self.total('nflx')

    def heating(self):
        """Heating rate (K/day) on layers with the c_p(T) law."""
        cp = CP_REF * (self.t / CP_T0) ** CP_EXP
        return self.total('hrts') * CP_NML / cp

    def olr(self):
        return self.total('uflx')[0] - self.total('dflx')[0]


def save(fig, savedir, name):
    if FIGURE_SUFFIX:
        stem, ext = os.path.splitext(name)
        name = '%s_%s%s' % (stem, FIGURE_SUFFIX, ext)
    path = os.path.join(savedir, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)


def scan_axes(ax, pdf, spec):
    """Draws the plot frame of a scanned figure across the axes, with the
    data limits of its frame, so that model curves land on its scale."""
    with tempfile.TemporaryDirectory() as tmp:
        stem = os.path.join(tmp, 'page')
        subprocess.run(['pdftoppm', '-f', str(spec['page']),
                        '-l', str(spec['page']), '-r', str(obs.FIGURE_DPI),
                        '-png', pdf, stem], check=True)
        name = [f for f in os.listdir(tmp) if f.endswith('.png')][0]
        image = mpimg.imread(os.path.join(tmp, name))
    left, top, right, bottom = (int(round(v)) for v in spec['box'])
    x0, x1 = spec['x']
    y0, y1 = spec['y']
    ax.imshow(image[top:bottom + 1, left:right + 1], extent=[x0, x1, y0, y1],
              aspect='auto', zorder=0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel(spec['xlabel'])
    ax.set_ylabel(spec['ylabel'])


def plot_pioneer(runs, pdf, savedir):
    fig, ax = plt.subplots(figsize=(6, 7))
    scan_axes(ax, pdf, obs.VIRA_FIG_6_14)
    for i, r in enumerate(runs):
        ax.plot(r.net_up(), r.z_lev, color=COLOURS[i % 4], lw=2,
                ls=STYLES[i % 4], label=r.label, zorder=2)
    ax.set_title('Net thermal flux: model over Pioneer Venus probes\n'
                 '(scan: Moroz et al. 1985, Fig. 6-14)')
    ax.legend(loc='lower right')
    save(fig, savedir, 'lw_val_pioneer.png')


def plot_haus_flux(runs, pdf, savedir):
    fig, ax = plt.subplots(figsize=(6, 6))
    scan_axes(ax, pdf, obs.HAUS_FIG_21A)
    for i, r in enumerate(runs):
        ax.plot(r.total('nflx'), r.z_lev, color=COLOURS[i % 4], lw=2,
                ls=STYLES[i % 4], label=r.label, zorder=2)
    ax.set_title('Net thermal flux: model over Haus et al. (2015)\n'
                 'Fig. 21A global mean (thermal: squares)')
    ax.legend(loc='upper right')
    save(fig, savedir, 'lw_val_haus_flux.png')


def plot_haus_cool(runs, pdf, savedir):
    fig, ax = plt.subplots(figsize=(7, 5))
    scan_axes(ax, pdf, obs.HAUS_FIG_23)
    for i, r in enumerate(runs):
        ax.plot(r.heating(), r.z_lay, color=COLOURS[i % 4], lw=2,
                ls=STYLES[i % 4], label=r.label, zorder=2)
    st = np.array(obs.SCHOFIELD_TAYLOR)
    ax.plot(-st[:, 5], st[:, 1], 'k^', ms=4, zorder=3,
            label='Schofield & Taylor (N. hemisphere)')
    ax.set_title('LW heating: model over Haus et al. (2015) Fig. 23\n'
                 '(global-mean thermal cooling: squares)')
    ax.legend(loc='lower right', fontsize=8)
    save(fig, savedir, 'lw_val_haus_cool.png')


def vpcm_global_mean(path):
    """Global-mean net upward LW flux on the mean pressures, and mean OLR,
    of a Venus PCM output file."""
    import netCDF4
    d = netCDF4.Dataset(path)
    w = np.asarray(d['aire'][:], dtype=float)
    def mean(q):
        q = np.asarray(q, dtype=float)
        return (q * w).sum(axis=(-2, -1)).mean(axis=0) / w.sum()
    lw = mean(d['LWnet'][:])
    p = mean(d['pres'][:])
    olr = float(mean(d['topl'][:]))
    # Net LW flux in the file is positive downward when it is negative at
    # the top, where the net flux is upward.
    if lw[np.argmin(p)] < 0.0:
        lw = -lw
    return p, lw, olr


def plot_upper(runs, vpcm, savedir):
    st = np.array(obs.SCHOFIELD_TAYLOR)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    for i, r in enumerate(runs):
        kw = dict(color=COLOURS[i % 4], ls=STYLES[i % 4], label=r.label)
        a1.plot(r.net_up(), r.p_lev / 1e5, **kw)
        a2.plot(-r.heating(), r.p_lay / 1e5, **kw)
    a1.plot(st[:, 3], st[:, 0], 'k^', ms=4, label='Schofield & Taylor')
    a2.plot(st[:, 5], st[:, 0], 'k^', ms=4, label='Schofield & Taylor')
    if vpcm is not None:
        p, lw, olr = vpcm
        a1.plot(lw, p / 1e5, 'k:', label='Venus PCM, own climate')
    a1.set_xlabel('Net upward flux (W m$^{-2}$)')
    a2.set_xlabel('Cooling rate (K/day)')
    a1.set_ylabel('Pressure (bar)')
    a1.set_yscale('log')
    a1.set_ylim(0.2, 1e-5)
    a1.set_xlim(40, 180)
    a2.set_xlim(-5, 60)
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle('Upper atmosphere: model and Schofield & Taylor '
                 '(Moroz et al. 1985, Table 6-9)')
    save(fig, savedir, 'lw_val_upper.png')


def planck_band_flux(t, lo, hi, n=400):
    """pi times the Planck radiance integrated over [lo, hi] m (W m-2)."""
    wl = np.geomspace(lo, hi, n)
    with np.errstate(over='ignore'):
        b = 2.0 * H_PLANCK * C_LIGHT ** 2 / wl ** 5 / \
            np.expm1(H_PLANCK * C_LIGHT / (wl * K_BOLTZ * t))
    return np.pi * TRAPZ(b, wl)


def brightness_temperature(flux, lo, hi):
    """Temperature (K) whose black-body flux over [lo, hi] m is flux."""
    if flux <= 0.0:
        return np.nan
    t_lo, t_hi = 20.0, 2000.0
    for _ in range(60):
        t_mid = 0.5 * (t_lo + t_hi)
        if planck_band_flux(t_mid, lo, hi) < flux:
            t_lo = t_mid
        else:
            t_hi = t_mid
    return 0.5 * (t_lo + t_hi)


def band_tb(run):
    """Brightness temperature (K) of the outgoing flux in each band."""
    return np.array([brightness_temperature(f, lo, hi)
                     for f, (lo, hi) in zip(run.uflx[:, 0], run.wl)])


def plot_venera15(runs, pdf, savedir):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    scan_axes(ax, pdf, obs.ZASOVA_FIG_1A)
    for i, r in enumerate(runs):
        nu = 1e-2 / r.wl[:, ::-1]
        ax.plot(nu.ravel(), np.repeat(band_tb(r), 2), color=COLOURS[i % 4],
                ls=STYLES[i % 4], lw=1.5, label=r.label, zorder=2)
    ax.set_title('Outgoing flux brightness temperature over Venera-15 '
                 'averages\n(scan: Zasova et al. 2006, Fig. 1a; curves 1-3 '
                 'low latitude)')
    ax.legend(loc='lower right')
    save(fig, savedir, 'lw_val_venera15.png')


def plot_tb(runs, savedir):
    fig, ax = plt.subplots(figsize=(10, 5))
    for lo, hi, kind, (t1, t2), src in obs.MOROZ_TB:
        colour = 'grey' if kind == 'nadir' else 'tab:red'
        ax.fill_between([lo, hi], [t1 - 0.5] * 2, [t2 + 0.5] * 2,
                        color=colour, alpha=0.35, lw=0)
    ax.fill_between([], [], [], color='grey', alpha=0.35,
                    label='Moroz et al. Table 6-2, nadir')
    ax.fill_between([], [], [], color='tab:red', alpha=0.35,
                    label='Moroz et al. Table 6-2, disk')
    for i, r in enumerate(runs):
        tb = band_tb(r)
        wl_um = r.wl * 1e6
        x = np.column_stack([wl_um[:, 0], wl_um[:, 1]]).ravel()
        y = np.repeat(tb, 2)
        ax.plot(x, y, color=COLOURS[i % 4], ls=STYLES[i % 4], lw=1,
                label=r.label)
    ax.set_xscale('log')
    ax.set_xlim(1.0, 400.0)
    ax.set_ylim(150, 320)
    ax.set_xlabel('Wavelength (um)')
    ax.set_ylabel('Brightness temperature of outgoing flux (K)')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=8)
    save(fig, savedir, 'lw_val_tb.png')


def cloud_per_band(run, slots, venus_sw):
    """Cloud optical depth [band, layer], all modes together."""
    mass = np.diff(run.p_lev) / GRAV
    tau = 0.0
    for _, fname, var, slot in CLOUD_SLOTS:
        stem, ext = os.path.splitext(fname)
        fname = stem + run.cloud_suffix + ext
        q = read_cdl(os.path.join(venus_sw, fname))[var]
        if len(q) != len(mass):
            raise SystemExit('%s has %d layers, the column %d'
                             % (fname, len(q), len(mass)))
        absorption, scattering = slots[slot]
        tau = tau + np.outer(absorption + scattering, q * mass)
    return tau


def plot_cloud(runs, spectral, venus_sw, savedir):
    ref = np.array(obs.HAUS_2016_CLOUD)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    print('Cloud: optical depth and altitude of unit depth from the top, '
          'against Haus et al. (2016) Table 2')
    for i, (r, (wl, slots)) in enumerate(zip(runs, spectral)):
        tau = cloud_per_band(r, slots, venus_sw)
        total = tau.sum(axis=1)
        z_t = np.array([cloud_top(r.z_lev, np.concatenate(
            [[0.0], np.cumsum(t)])) if t.sum() >= 1.0 else np.nan
            for t in tau])
        x = wl.ravel()
        kw = dict(color=COLOURS[i % 4], ls=STYLES[i % 4], lw=1,
                  label=r.label)
        a1.plot(x, np.repeat(total, 2), **kw)
        a2.plot(x, np.repeat(z_t, 2), **kw)
        for lam, tau_h, z_h in ref:
            inside = np.flatnonzero((wl[:, 0] <= lam) & (wl[:, 1] > lam))
            if inside.size:
                b = int(inside[0])
                print('  %s: %5.2f um (band %d): depth %6.2f (Haus %6.2f), '
                      'unit depth at %5.1f km (Haus %5.1f)'
                      % (r.label, lam, b + 1, total[b], tau_h, z_t[b], z_h))
    a1.plot(ref[:, 0], ref[:, 1], 'ks', label='Haus et al. 2016, Table 2')
    a2.plot(ref[:, 0], ref[:, 2], 'ks', label='Haus et al. 2016, Table 2')
    a1.set_ylabel('Total cloud optical depth')
    a2.set_ylabel('Altitude of unit optical depth from the top (km)')
    for a in (a1, a2):
        a.set_xscale('log')
        a.set_xlim(0.9, 400.0)
        a.set_xlabel('Wavelength (um)')
        a.grid(alpha=0.3, which='both')
        a.legend(fontsize=8)
    fig.suptitle('Cloud optics of the spectral file on the Haus standard '
                 'cloud')
    save(fig, savedir, 'lw_val_cloud.png')


def report(runs, vpcm):
    print('Outgoing flux: observed %.0f +/- %.0f W m-2; Haus et al. (2015) '
          '%.1f, (2016) %.1f' % (obs.OLR_OBS[0], obs.OLR_OBS[1],
                                 obs.OLR_HAUS_2015, obs.OLR_HAUS_2016))
    if vpcm is not None:
        print('  Venus PCM global mean (own climate): %.1f' % vpcm[2])
    for r in runs:
        print('%s: outgoing flux %.1f W m-2' % (r.label, r.olr()))
        net = r.net_up()
        order = np.argsort(r.z_lev)
        for z in REPORT_Z:
            print('  net upward flux at %5.1f km: %8.2f W m-2'
                  % (z, np.interp(z, r.z_lev[order], net[order])))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('runs', nargs='+', help='run_column_lw_venus directories')
    ap.add_argument('--label', nargs='+', help='one name per run')
    ap.add_argument('--vira-pdf', help='Moroz et al. (1985), for Fig. 6-14')
    ap.add_argument('--haus-pdf', help='Haus et al. (2015), for Figs. 21A '
                    'and 23')
    ap.add_argument('--zasova-pdf', help='Zasova et al. (2006), for Fig. 1a')
    ap.add_argument('--vpcm', help='Venus PCM output with LWnet, topl, pres, '
                    'aire')
    ap.add_argument('--spectral-file', nargs='+',
                    help='the spectral file of each run, for the cloud figure')
    ap.add_argument('--venus-sw', help='SOCRATES fork examples/venus_sw, '
                    'holding the cloud profiles')
    ap.add_argument('--savedir', help='directory for the figures '
                    '(default: SAVEDIR from .env)')
    ap.add_argument('--suffix', default='', help='added to figure names')
    args = ap.parse_args()
    global FIGURE_SUFFIX
    FIGURE_SUFFIX = args.suffix
    labels = args.label or [os.path.basename(os.path.normpath(d))
                            for d in args.runs]
    if len(labels) != len(args.runs):
        ap.error('give one label per run')
    savedir = args.savedir or default_savedir()
    if not savedir:
        ap.error('no --savedir, and no SAVEDIR from .env')
    os.makedirs(savedir, exist_ok=True)
    runs = [Run(d, l) for d, l in zip(args.runs, labels)]
    vpcm = vpcm_global_mean(args.vpcm) if args.vpcm else None
    report(runs, vpcm)
    if args.vira_pdf:
        plot_pioneer(runs, args.vira_pdf, savedir)
    if args.haus_pdf:
        plot_haus_flux(runs, args.haus_pdf, savedir)
        plot_haus_cool(runs, args.haus_pdf, savedir)
    if args.zasova_pdf:
        plot_venera15(runs, args.zasova_pdf, savedir)
    plot_upper(runs, vpcm, savedir)
    plot_tb(runs, savedir)
    if args.spectral_file:
        if len(args.spectral_file) != len(runs):
            ap.error('give one spectral file per run')
        if not args.venus_sw:
            ap.error('--spectral-file needs --venus-sw')
        spectral = [read_spectral_aerosols(f) for f in args.spectral_file]
        plot_cloud(runs, spectral, args.venus_sw, savedir)


if __name__ == '__main__':
    main()
