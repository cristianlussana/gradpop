"""Small netCDF helpers: read a box out of an open dataset, write a box file."""
from __future__ import annotations

import datetime as dt
import os

import numpy as np
import netCDF4

from . import __version__
from .domain import BIGEU, Box, lat_indices, lon_indices, lon_pieces
from .timeaxis import from_datetime64, start_to_end, to_datetime64

# Attributes not copied from the source variable (packing / ranges / chunking).
_SKIP_ATTRS = {
    "_FillValue", "missing_value", "valid_range", "actual_range", "_ChunkSizes",
    "scale_factor", "add_offset", "_Storage", "_ChunkSizes", "_DeflateLevel",
    "_Shuffle", "_Endianness", "_NoFill",
}

FILL = np.float32(np.nan)
OUT_TIME_UNITS = "hours since 1900-01-01 00:00:00"   # as our ERA5 files


def find_coord(ds, *names):
    for n in names:
        if n in ds.variables:
            return n
    raise KeyError(f"none of {names} in dataset")


def read_box(ds, var, t0=None, t1=None, levels=None, box: Box = BIGEU):
    """Read `var` inside `box` from an open netCDF4.Dataset (local or OPeNDAP).

    t0/t1: datetime64, select times with t0 <= t < t1 (None = all).
    Variables without a time dimension (constant fields) are read whole;
    then times is None and data has no time axis.
    levels: list of level values to keep (None = all levels, if any).
    Reads one plain hyperslab per contiguous longitude piece (and per level)
    so remote reads stay simple. Returns a dict with data (float32, NaN for
    missing), times, lat, lon, levels, var attrs, time attrs, n_reads.
    """
    v = ds.variables[var]
    # Read raw values: netCDF4's auto-mask would also hide values outside
    # valid_range; we only treat _FillValue / missing_value as missing and
    # count out-of-range values separately.
    v.set_auto_maskandscale(False)
    attrs = {k: v.getncattr(k) for k in v.ncattrs()}
    scale = attrs.get("scale_factor")
    offset = attrs.get("add_offset")
    miss = [attrs[k] for k in ("_FillValue", "missing_value") if k in attrs]
    dims = v.dimensions
    latname = find_coord(ds, "lat", "latitude")
    lonname = find_coord(ds, "lon", "longitude")
    tname = next((d for d in dims if d in ("time", "valid_time")), None)
    lev_dim = [d for d in dims if d not in (tname, latname, lonname)]
    if len(lev_dim) > 1:
        raise ValueError(f"unexpected dims {dims}")

    times = None
    time_attrs = {}
    ts = None
    if tname is not None:
        tvar = ds.variables[tname]
        time_attrs = {k: tvar.getncattr(k) for k in tvar.ncattrs()}
        times = to_datetime64(tvar[:], tvar.units)
        tsel = np.ones(times.size, bool)
        if t0 is not None:
            tsel &= times >= t0
        if t1 is not None:
            tsel &= times < t1
        tidx = np.where(tsel)[0]
        if tidx.size == 0:
            raise ValueError("no times selected")
        if not np.all(np.diff(tidx) == 1):
            raise ValueError("selected times not contiguous")
        ts = slice(int(tidx[0]), int(tidx[-1]) + 1)
        times = times[ts]

    lat_src = np.asarray(ds.variables[latname][:], dtype=np.float64)
    lon_src = np.asarray(ds.variables[lonname][:], dtype=np.float64)
    ilat = lat_indices(lat_src, box)
    lat_sl = slice(int(ilat.min()), int(ilat.max()) + 1)
    lat_order = ilat - lat_sl.start            # positions inside the slab
    ilon, lon_new = lon_indices(lon_src, box)
    pieces = lon_pieces(ilon)

    lev_vals = None
    lev_idx = [None]
    if lev_dim:
        lname = lev_dim[0]
        lev_src = np.asarray(ds.variables[lname][:], dtype=np.float64)
        if levels is None:
            lev_idx = list(range(lev_src.size))
        else:
            lev_idx = []
            for L in levels:
                hit = np.where(np.isclose(lev_src, L))[0]
                if hit.size != 1:
                    raise ValueError(f"level {L} not found in {lev_src}")
                lev_idx.append(int(hit[0]))
        lev_vals = lev_src[lev_idx]

    n_reads = 0
    out_lev = []
    for li in lev_idx:
        parts = []
        for a, b in pieces:
            idx = ([ts] if ts is not None else []) + ([li] if li is not None else []) \
                + [lat_sl, slice(a, b)]
            blk = v[tuple(idx)]
            n_reads += 1
            blk = np.asarray(blk)
            bad = np.zeros(blk.shape, bool)
            for mv in miss:
                bad |= blk == np.asarray(mv).astype(blk.dtype)
            blk = blk.astype(np.float32)
            if scale is not None:
                blk = blk * np.float32(scale)
            if offset is not None:
                blk = blk + np.float32(offset)
            blk[bad] = np.nan
            parts.append(blk)
        arr = np.concatenate(parts, axis=-1)[..., lat_order, :]
        out_lev.append(arr)
    if lev_dim:
        data = np.stack(out_lev, axis=1 if ts is not None else 0)
    else:
        data = out_lev[0]

    # Treat huge values (missing_value -9.97e36 not flagged) as missing too.
    data[np.abs(data) > 1e30] = np.nan

    n_out = 0
    vr = attrs.get("valid_range")
    if vr is not None and np.size(vr) == 2:
        with np.errstate(invalid="ignore"):
            n_out = int(((data < vr[0]) | (data > vr[1])).sum())

    return dict(
        data=data, times=times, lat=lat_src[ilat], lon=lon_new,
        levels=lev_vals, attrs=attrs, time_attrs=time_attrs,
        n_reads=n_reads, n_out_of_range=n_out,
    )


def write_box(path, res, var, kind, label=None, global_attrs=None,
              step_hours=3.0, complevel=4):
    """Write a read_box() result as a CF-ish netCDF4 file.

    kind: 'inst' (instantaneous) or 'accum'/'mean'/'max'/'min'.
    label: for interval kinds, how the SOURCE labels its intervals; must be
      given explicitly ('end' or 'start'), never read from file attributes
      (PSL's coordinate_defines is unreliable). Output is always end-labelled
      with time_bnds = (T - step, T].
    The file is written as <path>.part and renamed when complete; on error the
    partial file is removed and the error re-raised.
    """
    times = res["times"]
    bounds = None
    if times is None and kind != "inst":
        raise ValueError("a field without time axis must have kind 'inst'")
    if kind != "inst":
        if label == "start":
            times, bounds = start_to_end(times, step_hours)
        elif label == "end":
            step = np.timedelta64(int(round(step_hours * 3600)), "s")
            bounds = np.stack([times - step, times], axis=-1)
        else:
            raise ValueError(f"label must be 'end' or 'start' for kind={kind!r}, got {label!r}")

    tmp = str(path) + ".part"
    try:
        _write(tmp, res, var, times, bounds, global_attrs, complevel, label)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _write(path, res, var, times, bounds, global_attrs, complevel, label):
    has_time = times is not None
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        if has_time:
            ds.createDimension("time", None)
        if res["levels"] is not None:
            ds.createDimension("level", len(res["levels"]))
        ds.createDimension("latitude", res["lat"].size)
        ds.createDimension("longitude", res["lon"].size)

        if has_time:
            t = ds.createVariable("time", "f8", ("time",))
            t.units = OUT_TIME_UNITS
            t.calendar = "proleptic_gregorian"
            t.standard_name = "time"
            t.axis = "T"
            t[:] = from_datetime64(times, OUT_TIME_UNITS)
            if bounds is not None:
                ds.createDimension("nv", 2)
                t.bounds = "time_bnds"
                t.comment = "value at time T covers (T - step, T]: labelled by interval end"
                tb = ds.createVariable("time_bnds", "f8", ("time", "nv"))
                tb.units = OUT_TIME_UNITS
                tb[:] = from_datetime64(bounds, OUT_TIME_UNITS)

        if res["levels"] is not None:
            lv = ds.createVariable("level", "f4", ("level",))
            lv.units = "hPa"
            lv.positive = "down"
            lv.axis = "Z"
            lv[:] = res["levels"]
        la = ds.createVariable("latitude", "f8", ("latitude",))
        la.units = "degrees_north"
        la.standard_name = "latitude"
        la.stored_direction = "decreasing"
        la[:] = res["lat"]
        lo = ds.createVariable("longitude", "f8", ("longitude",))
        lo.units = "degrees_east"
        lo.standard_name = "longitude"
        lo[:] = res["lon"]

        tdim = ("time",) if has_time else ()
        tchunk = (1,) if has_time else ()
        dims = tdim + (("level",) if res["levels"] is not None else ()) + ("latitude", "longitude")
        chunks = tchunk + ((1,) if res["levels"] is not None else ()) + (res["lat"].size, res["lon"].size)
        dv = ds.createVariable(var, "f4", dims, zlib=True, complevel=complevel,
                               chunksizes=chunks, fill_value=FILL)
        dv.set_var_chunk_cache(size=1024 * 1024, nelems=1, preemption=0.75)
        for k, val in res["attrs"].items():
            if k not in _SKIP_ATTRS:
                dv.setncattr(k, val)
        dv[:] = res["data"]

        ga = dict(global_attrs or {})
        ga.setdefault("Conventions", "CF-1.7")
        now = dt.datetime.now(dt.timezone.utc)
        ga["history"] = (f"{now:%Y-%m-%dT%H:%M:%SZ} written by "
                         f"gradpop {__version__}")
        if bounds is not None:
            ga.setdefault("source_time_label", f"interval {label} (relabelled to end)"
                          if label == "start" else "interval end (kept)")
        for k, val in ga.items():
            ds.setncattr(k, val)
