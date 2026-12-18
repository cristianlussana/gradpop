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
import os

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


# --------------------------------------------------------------------------- #
# 6-hourly archive files (as written by aggregate_era5_6h.py / the downloader)
# --------------------------------------------------------------------------- #
LAT = np.array([60.0, 59.75, 59.5])
LON = np.array([5.0, 5.25, 5.5, 5.75])
PLEV = [1000, 950, 925, 900, 850, 700, 500, 300]      # order as cfgrib writes it
SFC6H = ["t2m", "mx2t", "mn2t", "fg10", "tp", "sf", "cp", "ssrd", "strd", "e", "ro",
         "msl", "sp", "d2m", "tcc", "tcwv", "sd", "rsn", "u10", "v10"]
PL6H = ["z", "t", "q", "u", "v", "cc"]


def sixh_value(var, t, lev=None):
    """Known value of `var` at stamp t (6h sfc: period ending at t; pl: at t)."""
    h = hours(t)
    base = {"t2m": 280.0, "mx2t": 285.0, "mn2t": 275.0, "fg10": 10.0, "tp": 0.001, "sf": 0.0005,
            "cp": 0.0002, "ssrd": 1.0e6, "strd": 2.0e6, "e": -0.0003, "ro": 0.0001,
            "msl": 101000.0, "sp": 100000.0, "d2m": 270.0, "tcc": 0.5, "tcwv": 10.0,
            "sd": 0.05, "rsn": 200.0, "u10": 3.0, "v10": -4.0,
            "z": 50000.0, "t": 250.0, "q": 0.002, "u": 10.0, "v": 5.0, "cc": 0.3}[var]
    small = {"tp": 1e-6, "sf": 1e-7, "cp": 1e-7, "e": 1e-7, "ro": 1e-7, "sd": 1e-6,
             "tcc": 1e-5, "q": 1e-7}.get(var, 1e-3)
    return base + small * (h % 997) + (0.0 if lev is None else lev / 100.0)


def _write_nc(path, var, times, values, levels=None):
    import xarray as xr
    import pandas as pd
    os.makedirs(os.path.dirname(path), exist_ok=True)
    coords = {"valid_time": pd.to_datetime(times), "latitude": LAT, "longitude": LON}
    dims = ("valid_time", "latitude", "longitude")
    if levels is not None:
        coords["isobaricInhPa"] = np.array(levels, dtype=float)
        dims = ("valid_time", "isobaricInhPa", "latitude", "longitude")
    xr.Dataset({var: (dims, values.astype(np.float32))}, coords=coords).to_netcdf(
        path, encoding={"valid_time": {"units": "hours since 1900-01-01", "dtype": "float64"}})


def write_6h_month(root, year, month, variables=SFC6H):
    """6h/sfc files: stamps day1 06 .. next month day1 00 (end-labelled)."""
    start = dt.datetime(year, month, 1, 6)
    n = calendar.monthrange(year, month)[1] * 4
    times = [start + dt.timedelta(hours=6 * i) for i in range(n)]
    for var in variables:
        vals = np.stack([np.full((3, 4), sixh_value(var, t)) for t in times])
        _write_nc(os.path.join(root, "6h", "sfc", var, f"{year}",
                               f"era5_6h_{var}_{year}{month:02d}.nc"), var, times, vals)


def write_plev_month(root, year, month, variables=PL6H):
    """nc/plev files: 00/06/12/18 UTC of the month."""
    start = dt.datetime(year, month, 1)
    n = calendar.monthrange(year, month)[1] * 4
    times = [start + dt.timedelta(hours=6 * i) for i in range(n)]
    for var in variables:
        vals = np.stack([np.stack([np.full((3, 4), sixh_value(var, t, lev)) for lev in PLEV])
                         for t in times])
        _write_nc(os.path.join(root, "nc", "plev", var, f"{year}",
                               f"era5_plev_{var}_{year}{month:02d}.nc"), var, times, vals, PLEV)


def write_const(root):
    import xarray as xr
    p = os.path.join(root, "nc", "const", "era5_const_lsm.nc")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    xr.Dataset({"lsm": (("latitude", "longitude"), np.ones((3, 4), np.float32))},
               coords={"latitude": LAT, "longitude": LON}).to_netcdf(p)
