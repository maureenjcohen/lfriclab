#!/usr/bin/env python3
"""Effect of a near-surface haze on the SOCRATES Venus longwave column.

Two sweeps (SOCRATES fork, examples/venus_sw), under DATA (default
data/lw_column):
  grey  run_haze_sweep_lw: <atm>_haze_w<omega>_none (no haze) and
        <atm>_haze_w<omega>_t<tau>_z<top>. Grey in every LW band, single-
        scattering albedo omega, optical depth tau, uniform mixing ratio from
        the surface to the top height. One group per omega.
  nspl  run_nspl_sweep_lw: <atm>_nspl_r<r_g>_none and
        <atm>_nspl_r<r_g>_c<centre>_t<tau>. The Venera 13 near-surface
        particulate layer of Kulkarni et al. (2025): Mie optics, log-normal
        radius r_g, Gaussian layer about the centre height, optical depth tau
        at 0.63 um. One group per r_g.

Printed, for each run:
  - LW heating (K/day, c_p(T) law) on the lowest layers, minus the no-haze
    run on the same file;
  - net LW flux (down - up, W m-2) at fixed levels, minus the no-haze run;
  - the stabilisation measure: heating at 4.7-6.5 km minus heating at
    1.35-2.2 km (layer means, mass-weighted), minus the no-haze run. A
    negative change means the haze warms the bottom of the superadiabatic
    layer relative to its middle.
The SW file holds no haze, so these LW differences are also the
differences in net (SW + LW) heating.

Figure: haze_lw_heating_<atm>.png (grey) or nspl_lw_heating_<atm>.png
(nspl), LW heating change against height, 0-12 km, one panel per group.

Usage: haze_sweep_lw.py [--sweep grey|nspl] [--atm vega2] [--data DIR]
                        [--savedir DIR]
Needs numpy and matplotlib.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lw_column_validation import Run

# Levels (km) for the net flux, as in the VeGa-2 record.
FLUX_Z = [0.0, 1.06, 4.0, 12.6, 45.8]
N_LOW = 12           # lowest layers printed
UPPER_BAND = (4.7, 6.5)
LOWER_BAND = (1.35, 2.2)


def sweep_grey(atm):
    """Groups (title, no-haze tag, [(label, tag, colour, width)])."""
    colours = {'z1': 'tab:blue', 'z3': 'tab:orange', 'z10': 'tab:green'}
    widths = {'t01': 0.8, 't05': 1.3, 't1': 1.9, 't5': 2.8}
    groups = []
    for wt, wval in [('w0', '0'), ('w05', '0.5'), ('w1', '1')]:
        cases = []
        for tt, tau in [('t01', 0.1), ('t05', 0.5), ('t1', 1.0), ('t5', 5.0)]:
            for zt, top in [('z1', 1.0), ('z3', 3.0), ('z10', 10.0)]:
                cases.append(('τ %g, top %g km' % (tau, top),
                              '%s_haze_%s_%s_%s' % (atm, wt, tt, zt),
                              colours[zt], widths[tt]))
        groups.append(('ω = %s' % wval, '%s_haze_%s_none' % (atm, wt),
                       cases))
    return groups, 'haze_lw_heating_%s.png' % atm, \
        'Grey near-surface haze'


def sweep_nspl(atm):
    colours = {'c35': 'tab:blue', 'c5': 'tab:orange'}
    widths = {'t19': 1.2, 't41': 2.5}
    groups = []
    for rt, rval in [('r06', '0.6'), ('r085', '0.85')]:
        cases = []
        for ct, c in [('c35', 3.5), ('c5', 5.0)]:
            for tt, tau in [('t19', 1.9), ('t41', 4.1)]:
                cases.append(('τ(0.63 µm) %g, centre %g km' % (tau, c),
                              '%s_nspl_%s_%s_%s' % (atm, rt, ct, tt),
                              colours[ct], widths[tt]))
        groups.append(('r_g = %s µm' % rval, '%s_nspl_%s_none' % (atm, rt),
                       cases))
    return groups, 'nspl_lw_heating_%s.png' % atm, \
        'Venera 13 near-surface particulate layer (Kulkarni et al. 2025)'


def band_mean(run, h, lo, hi):
    """Mass-weighted mean of a layer field over layers centred in [lo, hi]."""
    sel = (run.z_lay >= lo - 0.01) & (run.z_lay <= hi + 0.01)
    dp = np.diff(run.p_lev)
    return np.sum(h[sel] * dp[sel]) / np.sum(dp[sel])


def at_z(run, field, z):
    return field[int(np.argmin(np.abs(run.z_lev - z)))]


def stab(run):
    h = run.heating()
    return band_mean(run, h, *UPPER_BAND) - band_mean(run, h, *LOWER_BAND)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--sweep', choices=['grey', 'nspl'], default='grey')
    ap.add_argument('--atm', default='vega2')
    ap.add_argument('--data', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'data', 'lw_column'))
    ap.add_argument('--savedir', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'outputs'))
    a = ap.parse_args()
    groups, figname, title = (sweep_grey if a.sweep == 'grey'
                              else sweep_nspl)(a.atm)

    fig, axes = plt.subplots(1, len(groups), figsize=(4.4 * len(groups), 5),
                             sharey=True)
    for ax, (gtitle, base_tag, cases) in zip(np.atleast_1d(axes), groups):
        base = Run(os.path.join(a.data, base_tag), 'none')
        h0 = base.heating()
        f0 = base.total('nflx')
        s0 = stab(base)
        zl = base.z_lay[-N_LOW:]
        print('\n=== %s, no-haze run: stabilisation %+.5f K/day, '
              'OLR %.2f W m-2' % (gtitle, s0, base.olr()))
        print('No-haze LW heating (K/day):')
        print('%-30s' % 'layer centre (km)'
              + ''.join('%9.2f' % z for z in zl[::-1]))
        print('%-30s' % 'no haze'
              + ''.join('%+9.4f' % v for v in h0[-N_LOW:][::-1]))
        print('LW heating change (K/day):')
        rows = []
        for label, tag, colour, width in cases:
            r = Run(os.path.join(a.data, tag), tag)
            dh = r.heating() - h0
            df = r.total('nflx') - f0
            rows.append((label, df, stab(r) - s0, r.olr() - base.olr()))
            print('%-30s' % label
                  + ''.join('%+9.4f' % v for v in dh[-N_LOW:][::-1]))
            ax.plot(dh, r.z_lay, color=colour, lw=width, label=label)
        print('Net LW (down - up) change (W m-2) at %s km; '
              'stabilisation change (K/day); OLR change:'
              % ', '.join('%g' % z for z in FLUX_Z))
        for label, df, ds, dolr in rows:
            print('  %-30s' % label
                  + ' '.join('%+7.2f' % at_z(base, df, z) for z in FLUX_Z)
                  + '   %+.5f   %+.3f' % (ds, dolr))
        ax.axvline(0, color='k', lw=0.5)
        ax.set_title(gtitle)
        ax.set_xlabel('LW heating change (K/day)')
        if a.sweep == 'grey':
            ax.set_xscale('symlog', linthresh=1e-3)
        else:
            ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
        ax.set_ylim(0, 12)
        ax.grid(alpha=0.3)
    axes_list = np.atleast_1d(axes)
    axes_list[0].set_ylabel('Height (km)')
    axes_list[-1].legend(fontsize=7, loc='upper right')
    fig.suptitle('%s\nLW heating minus no-haze run, %s atmosphere'
                 % (title, a.atm), fontsize=11)
    fig.tight_layout()
    os.makedirs(a.savedir, exist_ok=True)
    out = os.path.join(a.savedir, figname)
    fig.savefig(out, dpi=150)
    print('\nWrote', out)


if __name__ == '__main__':
    main()
