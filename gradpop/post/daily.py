"""Generic daily engine: 6-hourly values of a dataset -> daily NetCDF files.

A dataset describes itself with a `Product` (variables, a reader for its
6-hourly values, grid, metadata). `run_month` then writes, for one month,
one file per day definition and kind:

  <out_root>/<def>/<kind>/YYYY/<prefix>_daily_<def>_<kind>_YYYYMM.nc

following the NORA3 daily datasets (NORA3_postproc scripts/make_daily.py):
  - time = D 00 UTC (the day label), time_bnds = the exact window;
  - a day is written only if all five 6-hourly stamps of its window are
    present (the product's reference variable is finite there); others are
    listed in <out_root>/logs/YYYY/daily_missing_YYYYMM.txt;
  - float32, zlib 4 + shuffle, one chunk per day (and level), BitRound with
    the variable's mantissa bits, _FillValue 9.96921e36;
  - each file is written as <name>.part and renamed when complete; existing
    files are skipped unless overwrite=True.

Memory: one variable at a time (its inputs for all stamps of the month);
output variables have a small chunk cache so written days go straight to disk.
"""
from __future__ import annotations

import datetime as dt
import os
import socket
from calendar import monthrange
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import netCDF4
import numpy as np

from .. import __version__
from . import derive as DV
from . import rules as R

FILL_VALUE = 9.96921e36            # as NORA3
COMPLEVEL = 4


@dataclass(frozen=True)
class OutVar:
    """One daily output variable.

    inputs  names of the 6-hourly source variables (in the order `derive` takes)
    derive  f(list_of_input_arrays, levels_hpa) -> field at ONE stamp; None = inputs[0]
    factor  applied to the stamp field (e.g. 1000 for m -> kg m-2)
    rule    daily rule (rules.RULES); 'uvdir' takes inputs (u, v)
    """
    name: str
    kind: str
    rule: str
    inputs: tuple
    units: str
    long_name: str
    keepbits: int
    standard_name: str = ""
    factor: float = 1.0
    derive: Optional[Callable] = None
    comment: str = ""


@dataclass
class Product:
    """A dataset's daily product.

    read(kind, var, stamps) -> float32 array (len(stamps), ...) with NaN where
    a stamp is not available. reference[kind] is the variable whose finite
    values tell that a 6-hourly stamp is present.
    """
    prefix: str                         # file name prefix, e.g. "era5"
    title: str                          # e.g. "ERA5"
    variables: Sequence[OutVar]
    read: Callable
    reference: dict
    latitude: np.ndarray
    longitude: np.ndarray
    levels_hpa: Sequence[float] = ()
    time_units: str = "hours since 1900-01-01 00:00:00"
    calendar: str = "proleptic_gregorian"
    global_attrs: dict = field(default_factory=dict)

    def vars_of(self, kind):
        return [v for v in self.variables if v.kind == kind]


def daily_path(out_root, prefix, defn, kind, year, month):
    return os.path.join(out_root, defn, kind, f"{year:04d}",
                        f"{prefix}_daily_{defn}_{kind}_{year:04d}{month:02d}.nc")


def missing_path(out_root, year, month):
    return os.path.join(out_root, "logs", f"{year:04d}", f"daily_missing_{year:04d}{month:02d}.txt")


def _num(t, units, calendar):
    return float(netCDF4.date2num(t, units, calendar))


def _create(path, product: Product, defn, kind, days):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    ds = netCDF4.Dataset(tmp, "w", format="NETCDF4")
    ny, nx = product.latitude.size, product.longitude.size
    u, cal = product.time_units, product.calendar
    ds.createDimension("time", len(days))
    ds.createDimension("bnds", 2)
    ds.createDimension("latitude", ny)
    ds.createDimension("longitude", nx)
    t = ds.createVariable("time", "f8", ("time",))
    t.setncatts({"units": u, "calendar": cal, "standard_name": "time", "axis": "T",
                 "long_name": "day label D at 00 UTC; the aggregation window is given by time_bnds",
                 "bounds": "time_bnds"})
    t[:] = [_num(dt.datetime(d.year, d.month, d.day), u, cal) for d in days]
    tb = ds.createVariable("time_bnds", "f8", ("time", "bnds"))
    tb.setncatts({"units": u, "calendar": cal})
    tb[:] = [[_num(a, u, cal) for a in R.window(defn, d)] for d in days]
    for name, vals, units in (("latitude", product.latitude, "degrees_north"),
                              ("longitude", product.longitude, "degrees_east")):
        v = ds.createVariable(name, "f8", (name,))
        v.setncatts({"standard_name": name, "long_name": name, "units": units,
                     "axis": "Y" if name == "latitude" else "X"})
        v[:] = vals
    dims = ("time", "latitude", "longitude")
    chunks = (1, ny, nx)
    if kind == "pl":
        ds.createDimension("pressure_level", len(product.levels_hpa))
        lev = ds.createVariable("pressure_level", "f4", ("pressure_level",))
        lev.setncatts({"units": "hPa", "standard_name": "air_pressure", "long_name": "pressure",
                       "positive": "down", "axis": "Z"})
        lev[:] = np.asarray(product.levels_hpa, dtype=np.float32)
        dims = ("time", "pressure_level", "latitude", "longitude")
        chunks = (1, 1, ny, nx)
    for ov in product.vars_of(kind):
        v = ds.createVariable(ov.name, "f4", dims, zlib=True, complevel=COMPLEVEL, shuffle=True,
                              chunksizes=chunks, fill_value=np.float32(FILL_VALUE))
        # a cache smaller than one chunk: written days go straight to disk
        v.set_var_chunk_cache(size=1024 * 1024, nelems=1)
        attrs = {"units": ov.units, "long_name": ov.long_name,
                 "cell_methods": R.CELL_METHODS[ov.rule], "aggregation_rule": ov.rule,
                 "precision_kept_mantissa_bits": int(ov.keepbits)}
        if ov.standard_name:
            attrs["standard_name"] = ov.standard_name
        if ov.comment:
            attrs["comment"] = ov.comment
        v.setncatts(attrs)
    kind_text = "surface" if kind == "sfc" else "pressure-level"
    ds.setncatts({
        "Conventions": "CF-1.8",
        "title": f"{product.title} daily {kind_text} fields, day definition {defn}",
        "day_definition": f"{defn}: {R.DEFINITIONS[defn][2]}",
        "time_label": f"time = D 00 UTC where D is the {R.DEFINITIONS[defn][1]} date of the window; "
                      "exact window in time_bnds",
        "aggregation": R.AGGREGATION_ATTR,
        **product.global_attrs,
        "software": f"gradpop {__version__}",
        "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} created on "
                   f"{socket.gethostname()} by gradpop.post.daily",
    })
    return ds, tmp


def _stamp_field(ov: OutVar, arrays, i, levels):
    if ov.derive is None:
        f = arrays[0][i]
    else:
        f = ov.derive([a[i] for a in arrays], levels)
    f = np.asarray(f, dtype=np.float32)
    return f * np.float32(ov.factor) if ov.factor != 1.0 else f


def run_month(product: Product, out_root, year, month, defs=("0606", "1818", "0000"),
              kinds=("sfc", "pl"), overwrite=False, log=print):
    """Write the daily files of one month. Returns {(defn, kind): ndays written}."""
    ndays = monthrange(year, month)[1]
    days = [dt.date(year, month, d) for d in range(1, ndays + 1)]
    written, missing_lines = {}, []
    levels = np.asarray(product.levels_hpa, dtype=np.float64)
    for kind in kinds:
        if not product.vars_of(kind):
            continue
        todo = [d for d in defs if overwrite or not os.path.exists(
            daily_path(out_root, product.prefix, d, kind, year, month))]
        if not todo:
            log(f"{year}{month:02d} {kind}: all files exist")
            continue
        needed = sorted({t for d in todo for day in days for t in R.stamps(d, day)})
        idx = {t: i for i, t in enumerate(needed)}
        ref = product.read(kind, product.reference[kind], needed)
        present = np.isfinite(ref.reshape(len(needed), -1)).any(axis=1)
        del ref
        valid = {}
        for d in todo:
            valid[d] = []
            for day in days:
                st = R.stamps(d, day)
                if all(present[idx[t]] for t in st):
                    valid[d].append(day)
                else:
                    miss = [f"{t:%Y-%m-%dT%H}" for t in st if not present[idx[t]]]
                    missing_lines.append(f"{d} {kind} {day} missing stamps {' '.join(miss)}")
        outs = {}
        for d in todo:
            if valid[d]:
                outs[d] = _create(daily_path(out_root, product.prefix, d, kind, year, month),
                                  product, d, kind, valid[d])
            else:
                log(f"{year}{month:02d} {kind} {d}: no complete day, no file")
        try:
            for ov in product.vars_of(kind):
                arrays = [product.read(kind, name, needed) for name in ov.inputs]
                if ov.rule == "uvdir":
                    u, v = (np.asarray(a, dtype=np.float32) * np.float32(ov.factor) for a in arrays)
                else:
                    fld = np.empty_like(arrays[0], dtype=np.float32)
                    for i in range(len(needed)):
                        fld[i] = _stamp_field(ov, arrays, i, levels)
                del arrays
                for d, (ds, _) in outs.items():
                    var = ds.variables[ov.name]
                    for j, day in enumerate(valid[d]):
                        k = [idx[t] for t in R.stamps(d, day)]
                        if ov.rule == "uvdir":
                            out = DV.direction(R.aggregate("trap", [u[i] for i in k]),
                                               R.aggregate("trap", [v[i] for i in k]))
                        else:
                            out = R.aggregate(ov.rule, [fld[i] for i in k])
                        var[j] = np.ma.masked_invalid(R.bitround(out, ov.keepbits))
                if ov.rule == "uvdir":
                    del u, v
                else:
                    del fld
        except BaseException:
            for ds, tmp in outs.values():
                ds.close()
                os.remove(tmp)
            raise
        for d, (ds, tmp) in outs.items():
            ds.close()
            os.replace(tmp, daily_path(out_root, product.prefix, d, kind, year, month))
            written[(d, kind)] = len(valid[d])
            log(f"{year}{month:02d} {kind} {d}: {len(valid[d])} days written")
    if missing_lines:
        p = missing_path(out_root, year, month)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write("\n".join(missing_lines) + "\n")
        log(f"{year}{month:02d}: {len(missing_lines)} incomplete day(s), listed in {p}")
    return written
