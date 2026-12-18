"""Derived fields, computed at every 6-hourly stamp before the daily rule.

Humidity formulas as in the ECMWF IFS (documentation Cy47r3, Part IV, 7.2.1):
saturation vapour pressure over water with the Tetens formula
  e_s(T) = 611.21 * exp(17.502 (T - 273.16) / (T - 32.19))   [Pa]
and q = eps e / (p - (1 - eps) e), eps = R_dry / R_vap = 0.621981.
Over water at all temperatures (as ERA5's 2 m dewpoint); relative humidity is
NOT clipped to [0, 1] (supersaturation and round-off stay visible).

Wind direction as NORA3_postproc (nora3_6h/winds.py): the direction the wind
blows FROM, clockwise from true north, in [0, 360).
"""
from __future__ import annotations

import numpy as np

EPS = 287.0597 / 461.5250          # R_dry / R_vap = 0.621981


def e_sat_water(t):
    """Saturation vapour pressure over water [Pa] at temperature t [K]."""
    t = np.asarray(t, dtype=np.float64)
    return 611.21 * np.exp(17.502 * (t - 273.16) / (t - 32.19))


def q_from_dewpoint(td, p):
    """Specific humidity [kg kg-1] from dewpoint td [K] and pressure p [Pa]."""
    e = e_sat_water(td)
    p = np.asarray(p, dtype=np.float64)
    return (EPS * e / (p - (1.0 - EPS) * e)).astype(np.float32)


def rh_from_q(q, t, p):
    """Relative humidity (fraction, over water) from q [kg kg-1], t [K], p [Pa]."""
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    e = q * p / (EPS + (1.0 - EPS) * q)
    return (e / e_sat_water(t)).astype(np.float32)


def speed(u, v):
    return np.hypot(np.asarray(u, dtype=np.float32), np.asarray(v, dtype=np.float32))


def direction(u, v):
    """Direction the wind blows FROM, clockwise from true north, degrees [0, 360)."""
    u = np.asarray(u, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    return (np.degrees(np.arctan2(-u, -v)) % 360.0).astype(np.float32)
