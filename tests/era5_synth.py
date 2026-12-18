"""Synthetic ERA5-like GRIB files (as returned by CDS) for the tests.

Small grid (3 x 5 points). Instantaneous fields: one message per hour.
Accumulated fields: as in the CDS hourly ERA5 GRIB, forecasts from 06 and
18 UTC with steps 1..12 (valid time = start + step). Value of every field =
hours since 1940-01-01 at its valid time + an offset per variable, so the
tests can check that each value lands on the right valid time.
"""
from __future__ import annotations

import calendar
import datetime as dt

import numpy as np

T0 = dt.datetime(1940, 1, 1)

# GRIB1 paramIds (ECMWF table 128)
PARAM = {"t2m": 167, "d2m": 168, "msl": 151, "tp": 228, "sf": 144, "e": 182,
         "z": 129, "t": 130, "q": 133, "lsm": 172}
ACCUM = {"tp", "sf", "e"}


def hours(t):
    return (t - T0).total_seconds() / 3600.0


def _template(eccodes, sample="regular_ll_sfc_grib1"):
    h = eccodes.codes_grib_new_from_samples(sample)
    for k, v in dict(Ni=5, Nj=3, latitudeOfFirstGridPointInDegrees=60,
                     latitudeOfLastGridPointInDegrees=59.5,
                     longitudeOfFirstGridPointInDegrees=5,
                     longitudeOfLastGridPointInDegrees=6,
                     iDirectionIncrementInDegrees=0.25, jDirectionIncrementInDegrees=0.25,
                     centre=98, table2Version=128).items():
        eccodes.codes_set(h, k, v)
    return h


def _write(eccodes, f, tmpl, var, date, value, step=None, level=None):
    h = eccodes.codes_clone(tmpl)
    eccodes.codes_set(h, "paramId", PARAM[var])
    eccodes.codes_set(h, "dataDate", int(date.strftime("%Y%m%d")))
    eccodes.codes_set(h, "dataTime", date.hour * 100)
    if level is not None:
        eccodes.codes_set(h, "level", int(level))
    if step is not None:
        eccodes.codes_set(h, "stepType", "accum")
        eccodes.codes_set(h, "startStep", step - 1)
        eccodes.codes_set(h, "endStep", step)
    eccodes.codes_set_values(h, np.full(15, float(value)))
    eccodes.codes_write(h, f)
    eccodes.codes_release(h)


def write_month(path, kind, year, month, variables, levels=(500, 850), truncate_hours=None):
    """Write one month as CDS would deliver it. variables: short names."""
    import eccodes
    start = dt.datetime(year, month, 1)
    end = start + dt.timedelta(days=calendar.monthrange(year, month)[1])
    if truncate_hours is not None:
        end = start + dt.timedelta(hours=truncate_hours)
    sample = "regular_ll_pl_grib1" if kind == "plev" else "regular_ll_sfc_grib1"
    tmpl = _template(eccodes, sample)
    step_h = 6 if kind == "plev" else 1
    with open(path, "wb") as f:
        for i, var in enumerate(variables):
            off = 1000.0 * i
            if kind == "const":
                _write(eccodes, f, tmpl, var, dt.datetime(1940, 1, 1), off)
            elif var in ACCUM:
                # forecasts from 06/18 UTC, steps 1..12; the first hours of a month
                # come from the 18 UTC forecast of the previous day (not before 1940-01-01 06)
                fc = start - dt.timedelta(hours=6)
                while fc < end:
                    if fc >= dt.datetime(1940, 1, 1, 6):
                        for s in range(1, 13):
                            vt = fc + dt.timedelta(hours=s)
                            if start <= vt < end:
                                _write(eccodes, f, tmpl, var, fc, hours(vt) + off, step=s)
                    fc += dt.timedelta(hours=12)
            else:
                t = start
                while t < end:
                    for lev in (levels if kind == "plev" else [None]):
                        _write(eccodes, f, tmpl, var, t, hours(t) + off + (lev or 0) / 10,
                               level=lev)
                    t += dt.timedelta(hours=step_h)
    eccodes.codes_release(tmpl)
