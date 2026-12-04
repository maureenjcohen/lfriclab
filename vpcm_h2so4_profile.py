#!/usr/bin/env python3
"""Writes the global-mean H2SO4 vapour profile of the Venus PCM as a text
table, in the layout of so_day_mean_vpcm.txt (SOCRATES fork,
examples/venus_sw), for mk_h2so4_column to turn into a column input.

The mean is over every column and output time, weighted by cell area
('aire'): the vapour sits below the cloud, where it has no diurnal cycle to
select on. The mass mixing ratio is vmr * 98.08 / mmean at each point, then
averaged the same way.

Usage: vpcm_h2so4_profile.py XINS_NC OUT_TXT
"""
import argparse

import netCDF4
import numpy as np

M_H2SO4 = 98.08   # g mol-1
GRAV = 8.87       # m s-2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('xins', help='Venus PCM output with h2so4, mmean, aire')
    ap.add_argument('out', help='text table to write')
    args = ap.parse_args()

    d = netCDF4.Dataset(args.xins)
    p = np.asarray(d['presnivs'][:], dtype=float)
    w = np.asarray(d['aire'][:], dtype=float)
    vmr = np.asarray(d['h2so4'][:], dtype=float)      # time, lev, lat, lon
    mmean = np.asarray(d['mmean'][:], dtype=float)
    temp = np.asarray(d['temp'][:], dtype=float)
    nt, nz, ny, nx = vmr.shape

    wsum = w.sum() * nt
    def mean(q):
        return (q * w[None, None]).sum(axis=(0, 2, 3)) / wsum

    vmr_m = mean(vmr)
    mmr_m = mean(vmr * M_H2SO4 / mmean)
    t_m = mean(temp)

    # Column on the half-way pressures, surface and top at the end levels.
    edges = np.concatenate(([p[0]], 0.5 * (p[1:] + p[:-1]), [p[-1]]))
    col = np.sum(mmr_m * (edges[:-1] - edges[1:])) / GRAV

    with open(args.out, 'w') as f:
        f.write('# H2SO4 vapour global-mean profile from the Venus PCM.\n'
                '# \n'
                "# Source: Venus PCM output, variable 'h2so4' (mol/mol) on "
                '%d pressure levels,\n'
                '#   %d x %d points, %d instantaneous outputs.\n'
                '# Averaging: over every column and output time, weighted '
                "by cell area ('aire').\n"
                '# Mass mixing ratio: vmr * %.2f / mmean at each point '
                "('mmean' = mean molar mass,\n"
                '#   g/mol), then averaged the same way.\n'
                '# Column of this profile (layer edges half-way between '
                'levels, g = %.2f m s-2): %.3e kg m-2.\n'
                '# \n'
                "# Columns: pressure (Pa, 'presnivs'), mean temperature (K),\n"
                '#          H2SO4 volume mixing ratio (mol/mol), H2SO4 mass '
                'mixing ratio (kg/kg)\n'
                % (nz, ny, nx, nt, M_H2SO4, GRAV, col))
        for k in range(nz):
            f.write('%.6e %8.2f %.4e %.4e\n'
                    % (p[k], t_m[k], vmr_m[k], mmr_m[k]))
    k = int(np.argmax(vmr_m))
    print('wrote %s; column %.3e kg m-2; peak %.2f ppm at %.3g Pa'
          % (args.out, col, vmr_m[k] * 1e6, p[k]))


if __name__ == '__main__':
    main()
