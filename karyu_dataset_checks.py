"""Read the Karyu et al. (2023) Venus GCM dataset and check two parts of our
implementation of their cloud scheme against it.

Karyu, H., et al. (2023), Vertical-wind-induced cloud opacity variation in low
latitudes simulated by a Venus GCM, J. Geophys. Res. Planets 128, e2022JE007595.
Data: Karyu (2022), Zenodo, doi:10.5281/zenodo.7118053.

The dataset is GrADS direct-access, big-endian float32, stored north to south
("yrev" in its .ctl). One record is one 128 x 64 level; each 3-hourly time
holds 15 variables x 52 sigma levels, in the order of VARS below. Pressure is
sigma x surface pressure; surface pressure (hPa) is in Ps.grd, 1872 times, of
which the second 936 belong to dataset_day2.

Checks:
  1. Saturation: in cloudy cells Karyu's H2SO4 vapour should equal the
     saturation mixing ratio of their Eq. 4, as coded in venus_cloud_column.py.
  2. Mode split: where all four modes' cloud is growing, the share of each
     mode's growth rate is compared with the split f_j(z) computed from the
     Haus et al. (2015) Table 1 profiles in venus_cloud_column.py.

The archive is streamed, so only the first few times are decompressed.

Usage: python3 karyu_dataset_checks.py [--data FILE] [--ps FILE] [--sig FILE]
                                       [--ntimes N] [--savedir DIR]
  --data     dataset_day2.tar.xz or dataset_day2.grd
  --ps       Ps.grd
  --sig      CSIG52.txt (full-level sigma)
  --ntimes   number of times from the start of the file (default 3)
  --savedir  where the report goes (default outputs)
"""
import argparse
import os
import tarfile

import numpy as np

import venus_cloud_column as vcc

KARYU_DIR = os.path.expanduser(
    '~/repos/lfric_venus_scoping/wp4_cloud_scheme/karyu_data')
NI, NJ, NK = 128, 64, 52
VARS = ['T', 'u', 'v', 'w', 'z', 'q1', 'q2', 'q3', 'q4', 'sulf', 'rho',
        'dq1', 'dq2', 'dq3', 'dq4']
REC_BYTES = 4 * NI * NJ
TIME_BYTES = REC_BYTES * NK * len(VARS)
PS_TIME_OFFSET = 936          # dataset_day2 starts at Ps.grd time 937
R_CO2 = vcc.R_UNIV / vcc.M_CO2
CLOUDY = 1.0e-7               # kg/kg total cloud for a cell to count as cloudy


def decode_time(buf):
    """One time's bytes -> dict of (NK, NJ, NI) arrays, latitude ascending."""
    a = np.frombuffer(buf, dtype='>f4').reshape(len(VARS), NK, NJ, NI)
    a = a[:, :, ::-1, :].astype(np.float64)
    return {name: a[i] for i, name in enumerate(VARS)}


def parse_zdef(ctl_text):
    """Nominal level heights (km) from the ZDEF entry of a GrADS .ctl."""
    words = ctl_text.split()
    i = words.index('ZDEF')
    n = int(words[i + 1])
    return np.array([float(x) for x in words[i + 3:i + 3 + n]])


def read_times(path, ntimes):
    """First ntimes times of a dataset file (.grd, or .tar.xz streamed), and
    the nominal level heights (km) from the .ctl (None for a bare .grd)."""
    if path.endswith('.grd'):
        with open(path, 'rb') as f:
            return [decode_time(f.read(TIME_BYTES)) for _ in range(ntimes)], None
    zdef = None
    with tarfile.open(path, mode='r|xz') as tar:
        for member in tar:
            if member.name.endswith('.ctl'):
                zdef = parse_zdef(tar.extractfile(member).read().decode())
            if member.name.endswith('.grd'):
                f = tar.extractfile(member)
                return [decode_time(f.read(TIME_BYTES)) for _ in range(ntimes)], zdef
    raise ValueError(f'no .grd member in {path}')


def read_ps(path, t, reverse):
    """Surface pressure (Pa) at dataset_day2 time index t."""
    with open(path, 'rb') as f:
        f.seek((PS_TIME_OFFSET + t) * REC_BYTES)
        ps = np.frombuffer(f.read(REC_BYTES), dtype='>f4').reshape(NJ, NI)
    ps = ps[::-1, :] if reverse else ps
    return ps.astype(np.float64) * 100.0


def ps_orientation(ps_path, sig, d):
    """Choose Ps.grd's latitude order by the ideal-gas check rho = p/(R T)."""
    errs = {}
    for reverse in (True, False):
        p = sig[:, None, None] * read_ps(ps_path, 0, reverse)[None]
        errs[reverse] = np.median(np.abs(d['rho'] * R_CO2 * d['T'] / p - 1.0))
    reverse = min(errs, key=errs.get)
    return reverse, errs


def pct(x, qs=(5, 50, 95)):
    return np.percentile(x, qs) if x.size else [np.nan] * len(qs)


def check_saturation(data, pressures):
    lines = ['Check 1: H2SO4 vapour against Eq. 4 saturation in cloudy cells',
             '-' * 64,
             f'cloudy: total cloud > {CLOUDY:g} kg/kg. ratio = vapour / q_sat.',
             f'{"level":>5} {"z km":>6} {"T K":>6} {"cells":>6} '
             f'{"ratio p5":>9} {"p50":>9} {"p95":>9} {"clear >1.01":>11}']
    allr = []
    for k in range(NK):
        r_c, r_x, zs, ts = [], [], [], []
        for d, p in zip(data, pressures):
            qc = d['q1'][k] + d['q2'][k] + d['q3'][k] + d['q4'][k]
            r = d['sulf'][k] / vcc.q_sat(p[k], d['T'][k])
            r_c.append(r[qc > CLOUDY])
            r_x.append(r[qc <= CLOUDY])
            zs.append(d['z'][k].mean())
            ts.append(d['T'][k].mean())
        r_c, r_x = np.concatenate(r_c), np.concatenate(r_x)
        if r_c.size == 0:
            continue
        allr.append(r_c)
        lo, med, hi = pct(r_c)
        lines.append(f'{k + 1:5d} {np.mean(zs) / 1e3:6.1f} {np.mean(ts):6.1f} '
                     f'{r_c.size:6d} {lo:9.4f} {med:9.4f} {hi:9.4f} '
                     f'{int((r_x > 1.01).sum()):11d}')
    allr = np.concatenate(allr)
    lo, med, hi = pct(allr)
    lines.append(f'all cloudy cells: {allr.size}, ratio p5/p50/p95 = '
                 f'{lo:.4f} / {med:.4f} / {hi:.4f}')
    # Eq. 4 with the Ayers et al. (1980) constant, ln p0 = 16.259 - 10156/T0,
    # in place of the printed L = 11.695, differs from it by a constant factor.
    ayers = np.exp(16.259 - 10156.0 / 360.15 + 11.695)
    lines.append(f'factor from ln p0 = 16.259 - 10156/360.15 = '
                 f'{16.259 - 10156.0 / 360.15:.3f} instead of -11.695: {ayers:.4f}')
    return lines


def check_split(data, pressures, zdef):
    lines = ['Check 2: share of each mode in the cloud growth rate',
             '-' * 52,
             'cells where all four dq > 0. "sat" also requires vapour within 1 %',
             'of saturation. Haus = venus_cloud_column.mode_split, Karyu sizes.',
             'Columns per mode: median share (sat cells) [Haus split at the',
             'level\'s mean height] {Haus split at the level\'s nominal .ctl height}.']
    head = f'{"level":>5} {"z km":>6} {"cells":>6} {"sat":>6}'
    for name in vcc.MODE_NAMES:
        head += f' {"mode " + name:>16}'
    lines.append(head)
    r_g = vcc.SIZE_SETS['Karyu (2023)']
    w_acid, rho = vcc.COMPOSITION['Karyu (2023)']
    for k in range(NK):
        shares, sat_shares, zs = [], [], []
        for d, p in zip(data, pressures):
            dq = np.array([d[f'dq{j}'][k] for j in range(1, 5)])
            grow = np.all(dq > 0.0, axis=0)
            sat = grow & (np.abs(d['sulf'][k] / vcc.q_sat(p[k], d['T'][k]) - 1.0)
                          < 0.01)
            f = dq / dq.sum(axis=0)
            shares.append(f[:, grow])
            sat_shares.append(f[:, sat])
            zs.append(d['z'][k].mean())
        shares = np.concatenate(shares, axis=1)
        sat_shares = np.concatenate(sat_shares, axis=1)
        if shares.shape[1] == 0:
            continue
        z_km = np.mean(zs) / 1e3
        haus = vcc.mode_split(np.array([z_km]), r_g, w_acid, rho)[:, 0]
        use = sat_shares if sat_shares.shape[1] else shares
        row = f'{k + 1:5d} {z_km:6.1f} {shares.shape[1]:6d} {sat_shares.shape[1]:6d}'
        for j in range(4):
            row += f'   {np.median(use[j]):5.3f} [{haus[j]:5.3f}]'
        lines.append(row)
        if zdef is not None:
            nom = vcc.mode_split(np.array([zdef[k]]), r_g, w_acid, rho)[:, 0]
            lines.append(f'{"nominal":>12} {zdef[k]:5.1f} km' + ' ' * 2
                         + ''.join(f'   {"":5s} {{{nom[j]:5.3f}}}' for j in range(4)))
        spread = np.percentile(use, 75, axis=1) - np.percentile(use, 25, axis=1)
        lines.append(' ' * 25 + 'IQR ' + '  '.join(f'{s:5.3f}' for s in spread))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default=os.path.join(KARYU_DIR, 'dataset_day2.tar.xz'))
    ap.add_argument('--ps', default=os.path.join(KARYU_DIR, 'scripts', 'Ps.grd'))
    ap.add_argument('--sig', default=os.path.join(KARYU_DIR, 'scripts', 'CSIG52.txt'))
    ap.add_argument('--ntimes', type=int, default=3)
    ap.add_argument('--savedir', default='outputs')
    args = ap.parse_args()
    os.makedirs(args.savedir, exist_ok=True)

    sig = np.loadtxt(args.sig)
    data, zdef = read_times(args.data, args.ntimes)
    reverse, errs = ps_orientation(args.ps, sig, data[0])
    pressures = [sig[:, None, None] * read_ps(args.ps, t, reverse)[None]
                 for t in range(args.ntimes)]

    report = [f'Karyu dataset: {args.data}, first {args.ntimes} times',
              'Ps.grd latitude order chosen by rho = p/(R_CO2 T); median |error|: '
              f'reversed {errs[True]:.2e}, as stored {errs[False]:.2e} -> '
              f'{"reversed" if reverse else "as stored"}', '']
    report += check_saturation(data, pressures) + ['']
    report += check_split(data, pressures, zdef)
    text = '\n'.join(report)
    print(text)
    with open(os.path.join(args.savedir, 'karyu_dataset_checks.txt'), 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
