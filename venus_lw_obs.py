"""Published Venus longwave values for checking the SOCRATES column model.

Each table is transcribed from the printed page. Units are those of the
source: pressure in bar, altitude in km, flux in W m-2, cooling in K per
Earth day, wavelength in micrometres, brightness temperature in K.

Figures whose curves are not tabulated are not digitised. Each is drawn as
the scanned page behind the model curves, placed by the axis calibration
below: the pixel box of the plot frame on the page rendered at FIGURE_DPI,
and the data values at the frame's edges.

Sources:
  Moroz et al. (1985), "Solar and thermal radiation in the Venus
    atmosphere", Adv. Space Res. 5(11), 197-232 (VIRA, chapter VI).
  Haus, Kappel and Arnold (2015), "Radiative heating and cooling in the
    middle and lower atmosphere of Venus and responses to atmospheric and
    spectroscopic parameter variations", Planet. Space Sci. 117, 262-294.
  Haus et al. (2016), "Radiative energy balance of Venus based on improved
    models of the middle and lower atmosphere", Icarus 272, 178-205.
  Zasova et al. (2006), "Exploration of Venus with the Venera-15 IR
    Fourier spectrometer and the Venus Express Planetary Fourier
    Spectrometer", Cosmic Research 44(4), 349-363.
"""

# Moroz et al. (1985) Table 6-9, from Schofield and Taylor (1983b):
# northern-hemisphere mean thermal profile derived from the Pioneer Venus
# orbiter infrared radiometer. The net flux is upward.
# (pressure bar, altitude km, temperature K, net flux W m-2,
#  net flux divergence W m-2 per layer, cooling K/day, time constant days)
SCHOFIELD_TAYLOR = [
    (0.275e-04, 99.86, 176.45, 156.97, 0.13, 37.95, 0.85),
    (0.384e-04, 98.55, 175.10, 156.92, 0.16, 33.48, 0.93),
    (0.536e-04, 97.25, 173.74, 156.86, 0.19, 29.00, 1.04),
    (0.749e-04, 95.97, 172.70, 156.78, 0.23, 25.27, 1.15),
    (0.104e-03, 94.69, 171.98, 156.69, 0.28, 22.13, 1.27),
    (0.146e-03, 93.42, 171.71, 156.57, 0.34, 19.32, 1.40),
    (0.203e-03, 92.14, 171.93, 156.44, 0.41, 16.73, 1.56),
    (0.284e-03, 90.86, 172.74, 156.27, 0.49, 14.36, 1.76),
    (0.396e-03, 89.58, 174.31, 156.07, 0.59, 12.36, 1.99),
    (0.553e-03, 88.28, 176.69, 155.83, 0.73, 10.91, 2.25),
    (0.772e-03, 86.96, 179.91, 155.52, 0.93, 10.01, 2.53),
    (0.108e-02, 85.61, 183.69, 155.12, 1.19, 9.18, 2.90),
    (0.150e-02, 84.24, 187.67, 154.84, 1.45, 7.98, 3.43),
    (0.210e-02, 82.84, 191.88, 154.05, 1.78, 7.04, 4.00),
    (0.293e-02, 81.40, 196.75, 153.19, 2.57, 7.30, 4.23),
    (0.409e-02, 79.93, 202.18, 151.81, 4.14, 8.41, 4.15),
    (0.570e-02, 78.42, 207.59, 149.69, 6.38, 9.30, 4.11),
    (0.796e-02, 76.87, 212.51, 146.66, 9.07, 9.48, 4.28),
    (0.111e-01, 75.29, 216.98, 142.58, 12.24, 9.17, 4.61),
    (0.155e-01, 73.67, 221.00, 137.27, 15.95, 8.57, 5.10),
    (0.216e-01, 72.03, 224.47, 130.55, 20.15, 7.76, 5.80),
    (0.302e-01, 70.37, 227.89, 122.25, 25.21, 6.96, 6.73),
    (0.421e-01, 68.68, 231.19, 112.23, 29.75, 5.89, 8.25),
    (0.588e-01, 66.97, 234.33, 101.21, 33.07, 4.69, 10.70),
    (0.821e-01, 65.23, 238.34, 89.10, 36.33, 3.70, 14.46),
]

# Global-mean outgoing thermal flux (W m-2). Titov et al. (2007) give
# 157 +/- 6 for the absorbed solar flux, equal to the outgoing flux in
# global balance (as quoted by Haus et al. 2015). Haus et al.
# (2015) compute 159.7 at 140 km for their standard model.
OLR_OBS = (157.0, 6.0)
OLR_HAUS_2015 = 159.7
# Haus et al. (2016), with temperature and gas profiles retrieved from
# Venus Express VIRTIS in place of VIRA.
OLR_HAUS_2016 = 155.5

# Haus et al. (2016) Table 2: total optical depth of their standard cloud
# model, the model of the column runs, and the altitude where the optical
# depth accumulated from the top reaches 1.
# (wavelength um, optical depth, altitude km)
HAUS_2016_CLOUD = [
    (15.0, 15.29, 59.35),
    (10.0, 28.34, 66.56),
    (5.0, 25.59, 66.39),
    (2.5, 32.09, 68.93),
    (1.5, 39.95, 71.33),
    (1.0, 35.00, 70.81),
    (0.55, 34.72, 70.45),
    (0.35, 33.17, 70.23),
    (0.2, 31.84, 70.04),
]

# Moroz et al. (1985) Table 6-2, infrared rows: brightness temperature
# (lowest, highest) in K over a wavelength range (um), nadir or disk
# averaged. A single value has lowest = highest.
# (lo um, hi um, kind, (T lowest, T highest), source)
MOROZ_TB = [
    (8.0, 14.0, 'nadir', (231.0, 239.0), 'ground-based, planet average'),
    (8.0, 14.0, 'disk', (220.0, 226.0), 'ground-based'),
    (11.3, 11.6, 'nadir', (238.0, 244.0), 'Taylor et al. 1980, 1983'),
    (14.6, 14.8, 'nadir', (170.0, 185.0), 'Taylor et al.; Venera 15, 16'),
    (6.0, 12.0, 'nadir', (225.0, 250.0), 'Venera 15, 16'),
    (18.0, 31.0, 'nadir', (240.0, 265.0), 'Venera 15, 16'),
    (31.0, 38.0, 'nadir', (244.0, 244.0), 'Courtin et al. 1979'),
    (45.0, 110.0, 'nadir', (245.0, 245.0), 'Ward et al. 1977'),
    (47.0, 67.0, 'nadir', (255.0, 255.0), 'Courtin et al. 1979'),
    (71.0, 94.0, 'nadir', (238.0, 238.0), 'Courtin et al. 1979'),
    (114.0, 196.0, 'nadir', (282.0, 282.0), 'Courtin et al. 1979'),
    (40.0, 400.0, 'disk', (250.0, 250.0), 'Whitcomb 1979'),
]

# Resolution at which the pages below are rendered for the overlays.
FIGURE_DPI = 200

# Moroz et al. (1985) Figure 6-14 (PDF page 35): net thermal flux (upward,
# W m-2) against altitude (km) from the four Pioneer Venus probes
# (Revercomb et al. 1983), with error bars, below about 65 km; and
# calculated profiles for constant H2O mixing ratios (dashed) and the
# Venera 11 H2O profile (solid). Corrected on the assumption that the net
# flux at 14 km is below 16 W m-2.
VIRA_FIG_6_14 = {
    'page': 35,
    'box': (436.5, 487.0, 1365.5, 1668.5),   # left, top, right, bottom (px)
    'x': (0.0, 109.6),
    'y': (0.0, 70.0),
    'xlabel': 'Net upward thermal flux (W m$^{-2}$)',
    'ylabel': 'Altitude (km)',
}

# Haus et al. (2015) Figure 21A (PDF page 17): global-mean solar and
# thermal net flux (downward, W m-2), against altitude (km). The thermal
# curve is the one with squares.
HAUS_FIG_21A = {
    'page': 17,
    'box': (408.0, 863.5, 804.0, 1345.5),
    'x': (-200.0, 200.0),
    'y': (0.0, 100.0),
    'xlabel': 'Net downward flux (W m$^{-2}$)',
    'ylabel': 'Altitude (km)',
}

# Haus et al. (2015) Figure 23 (PDF page 18): temperature change rates
# (K/day) at 40-100 km. The global-mean thermal cooling is the solid curve
# with squares, at negative values.
HAUS_FIG_23 = {
    'page': 18,
    'box': (978.5, 721.0, 1516.4, 1042.0),
    'x': (-50.0, 80.0),
    'y': (40.0, 100.0),
    'xlabel': 'Temperature change rate (K/day)',
    'ylabel': 'Altitude (km)',
}

# Zasova et al. (2006) Figure 1a (PDF page 3): Venera-15 Fourier
# spectrometer brightness temperature (K) against wavenumber (cm-1),
# averaged over groups of spectra. Curves 1-3 are low latitudes (1, 2:
# latitude below 35 degrees at two ranges of local time; 3: within 10
# degrees of the equator); 6 is the polar "hot dipole".
ZASOVA_FIG_1A = {
    'page': 3,
    'box': (464.0, 115.0, 1226.0, 727.5),
    'x': (250.6, 1595.3),
    'y': (166.2, 289.3),
    'xlabel': 'Wavenumber (cm$^{-1}$)',
    'ylabel': 'Brightness temperature (K)',
}
