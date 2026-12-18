"""Day definitions and daily aggregation rules (identical to NORA3_postproc).

Each 6-hourly value stamped T covers (T-6h, T] (period fields) or is the
value at T (instantaneous fields). A day definition is a 24-hour window
(start, end] with start/end on 00/06/12/18 UTC; it contains five 6-hourly
stamps s0 = start, s1 = start+6h, ..., s4 = end.

  definition  label  window for day D           convention
  0606        end    (D-1 06 UTC, D 06 UTC]     MET Norway / Frost / seNorge
  1818        end    (D-1 18 UTC, D 18 UTC]     MET Norway / Frost
  0000        start  (D 00 UTC,   D+1 00 UTC]   calendar day D

Aggregation rules
  sum    sum of s1..s4                 (6-hour sums; s0 lies before the window)
  mean4  mean of s1..s4                (6-hour means of hourly values -> 24 h mean)
  max4   max of s1..s4                 (6-hour maxima)
  min4   min of s1..s4                 (6-hour minima)
  trap   (s0/2 + s1 + s2 + s3 + s4/2)/4  instantaneous values, trapezoidal rule
  uvdir  direction of the daily (trapezoidal) mean u10, v10

Copied from NORA3_postproc (nora3_6h/daily.py, nora3_6h/compress.py,
nora3_6h/winds.py) so that the numbers are identical; tests check the formulas.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

H6 = dt.timedelta(hours=6)
DAY = dt.timedelta(days=1)

# definition -> (end of the window relative to D 00 UTC, label, description)
DEFINITIONS = {
    "0606": (dt.timedelta(hours=6), "end", "(D-1 06 UTC, D 06 UTC], labelled with the end date D "
             "(MET Norway/Frost convention)"),
    "1818": (dt.timedelta(hours=18), "end", "(D-1 18 UTC, D 18 UTC], labelled with the end date D "
             "(MET Norway/Frost convention)"),
    "0000": (dt.timedelta(hours=24), "start", "(D 00 UTC, D+1 00 UTC], labelled with the calendar day D "
             "it covers (start date)"),
}

RULES = ("sum", "mean4", "max4", "min4", "trap", "uvdir")

CELL_METHODS = {
    "sum": "time: sum (sum of the four 6-hour sums in the day)",
    "mean4": "time: mean (mean of the four 6-hour means = mean of the 24 hourly values)",
    "max4": "time: maximum (maximum of the four 6-hour maxima)",
    "min4": "time: minimum (minimum of the four 6-hour minima)",
    "trap": "time: mean (trapezoidal rule over the five 6-hourly values at the window start, "
            "+6h, +12h, +18h and end: weights 1/8, 1/4, 1/4, 1/4, 1/8)",
    "uvdir": "time: mean (direction the daily mean wind blows FROM, from trapezoidal mean u10 and v10)",
}

AGGREGATION_ATTR = ("sums/means/max/min of 6-hour windows use the four 6-hourly values ending in the "
                    "window (the value at the window start covers the 6 hours before it and is skipped); "
                    "instantaneous fields use the five 6-hourly values from window start to end with "
                    "the trapezoidal rule")


def window(defn: str, day: dt.date) -> tuple[dt.datetime, dt.datetime]:
    """(start, end) of the day window."""
    end = dt.datetime(day.year, day.month, day.day) + DEFINITIONS[defn][0]
    return end - DAY, end


def stamps(defn: str, day: dt.date) -> list[dt.datetime]:
    """The five 6-hourly time stamps s0..s4 of the window."""
    start, _ = window(defn, day)
    return [start + k * H6 for k in range(5)]


def aggregate(rule: str, values) -> np.ndarray:
    """Apply `rule` to the five arrays [s0, s1, s2, s3, s4] (any shape)."""
    if len(values) != 5:
        raise ValueError("need the five 6-hourly values s0..s4")
    s = values
    if rule == "sum":
        out = s[1] + s[2] + s[3] + s[4]
    elif rule == "mean4":
        out = (s[1] + s[2] + s[3] + s[4]) / 4.0
    elif rule == "max4":
        out = np.fmax(np.fmax(s[1], s[2]), np.fmax(s[3], s[4]))
    elif rule == "min4":
        out = np.fmin(np.fmin(s[1], s[2]), np.fmin(s[3], s[4]))
    elif rule == "trap":
        out = (0.5 * s[0] + s[1] + s[2] + s[3] + 0.5 * s[4]) / 4.0
    else:
        raise ValueError(f"rule {rule!r} cannot be applied to values")
    return np.asarray(out, dtype=np.float32)


# --------------------------------------------------------------------------- #
# BitRound (NORA3_postproc nora3_6h/compress.py)
# --------------------------------------------------------------------------- #
_MANTISSA_BITS = 23


def bitround(a: np.ndarray, keepbits: int) -> np.ndarray:
    """Keep `keepbits` float32 mantissa bits, round to nearest (ties to even).

    Kloewer et al. (2021); relative error <= 2**-(keepbits+1); zeros stay zero,
    NaN stays NaN.
    """
    a = np.ascontiguousarray(a, dtype=np.float32)
    if keepbits >= _MANTISSA_BITS:
        return a
    if keepbits < 1:
        raise ValueError("keepbits must be >= 1")
    drop = _MANTISSA_BITS - keepbits
    b = a.view(np.uint32).copy()
    half_minus_one = np.uint32((1 << (drop - 1)) - 1)
    lsb = (b >> np.uint32(drop)) & np.uint32(1)
    b += half_minus_one + lsb
    b &= np.uint32((0xFFFFFFFF >> drop) << drop)
    out = b.view(np.float32)
    nan = np.isnan(a)
    if nan.any():
        out[nan] = np.nan
    return out
