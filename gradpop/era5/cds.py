"""CDS request and GRIB -> NetCDF conversion for one ERA5 month.

One CDS request per month and kind, all variables together, as GRIB (no
server-side NetCDF conversion). The GRIB is converted to one NetCDF file per
variable; accumulated / max / min fields come from cfgrib as
(time = forecast start, step) and are put on one valid_time axis. A month is
accepted only if every variable has all time steps.

Output encoding (since 18 Dec 2026): valid_time as double, hours since
1900-01-01, standard_name/axis set; no _FillValue on coordinates; data float32,
zlib level 4, NaN fill. (Hourly sfc files written before 18 Dec have int64
time; same values.)
"""
from __future__ import annotations

import calendar
import os

from ..domain import BIGEU, Box
from . import archive, catalog

TIME_UNITS = "hours since 1900-01-01 00:00:00"
CALENDAR = "proleptic_gregorian"


# --------------------------------------------------------------------------- #
# request
# --------------------------------------------------------------------------- #
def request(kind, year, month, variables=None, levels=None, times=None, box: Box = BIGEU):
    """CDS request dict for one month (const: one time step on 1940-01-01)."""
    variables = list(variables or catalog.cds_names(kind))
    times = list(times or catalog.TIMES[kind])
    if kind == "const":
        year, month, days = catalog.FIRST_YEAR, 1, ["01"]
    else:
        days = [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)]
    req = {
        "product_type": ["reanalysis"],
        "variable": variables,
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": days,
        "time": times,
        "area": box.cds_area,
        "data_format": "grib",
        "download_format": "unarchived",
    }
    if kind == "plev":
        req["pressure_level"] = list(levels or catalog.PLEV_LEVELS)
    return req


def retrieve(kind, req, target):
    """Run the CDS request; the file appears under `target` only when complete."""
    import cdsapi   # only needed for downloading
    # progress=False: no progress bar (it floods SGE log files)
    client = cdsapi.Client(retry_max=8, sleep_max=60, quiet=True, progress=False)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    client.retrieve(catalog.DATASETS[kind], req, target + ".part")
    os.replace(target + ".part", target)


# --------------------------------------------------------------------------- #
# conversion
# --------------------------------------------------------------------------- #
def to_valid_time(da):
    """Give a cfgrib field a single 'valid_time' axis (first dimension).

    Instantaneous fields come as (time, ...). Accumulated / min / max fields
    come as (time = forecast start, step, ...): stacked and relabelled by
    valid time = time + step; all-NaN combinations dropped.
    """
    dims = da.dims
    if "step" in dims and "time" in dims:
        da = da.stack(vt=("time", "step"))
        vt = da["valid_time"].values
        da = da.drop_vars([c for c in ("time", "step", "valid_time", "vt")
                           if c in da.coords]).assign_coords(vt=vt)
        da = da.rename(vt="valid_time")
        keep = da.notnull().any([d for d in da.dims if d != "valid_time"])
        da = da.sel(valid_time=keep.values)
    elif "step" in dims:
        da = da.swap_dims(step="valid_time")
    elif "time" in dims:
        if "valid_time" in da.coords:
            da = da.drop_vars("valid_time")
        da = da.rename(time="valid_time")
    elif "valid_time" in da.coords:
        da = da.expand_dims("valid_time")
    da = da.drop_vars([c for c in ("time", "step", "number", "surface")
                       if c in da.coords and c not in da.dims], errors="ignore")
    da = da.sortby("valid_time")
    return da.transpose("valid_time", ...)


def expected_steps(kind, year, month, times=None):
    ndays = calendar.monthrange(year, month)[1]
    return ndays * len(times or catalog.TIMES[kind])


def check_times(n, var, kind, year, month, times=None):
    """Refuse incomplete months (e.g. a truncated GRIB file)."""
    if kind == "const":
        return
    expected = expected_steps(kind, year, month, times)
    # ERA5 starts 1940-01-01 00 UTC; accumulated / max / min fields from 07 UTC
    ok = n == expected or (year == catalog.FIRST_YEAR and month == 1 and n == expected - 7)
    if not ok:
        raise ValueError(f"{var}: {n} time steps, expected {expected}")


def encoding(var, coords):
    enc = {var: {"zlib": True, "complevel": 4, "dtype": "float32"},
           "valid_time": {"units": TIME_UNITS, "calendar": CALENDAR,
                          "dtype": "float64", "_FillValue": None}}
    for c in ("latitude", "longitude", "isobaricInhPa"):
        if c in coords:
            enc[c] = {"_FillValue": None}
    return enc


def convert(fgrib, root, kind, year, month, nvars=None, times=None):
    """GRIB -> one NetCDF per variable. Existing NetCDF files are kept (skipped).

    Returns a list of "var(nsteps)" for the files written. Raises if a
    variable is incomplete or fewer than `nvars` variables exist afterwards.
    """
    import cfgrib
    nvars = nvars if nvars is not None else len(catalog.VARIABLES[kind])
    written, found = [], set()
    for ds in cfgrib.open_datasets(fgrib, backend_kwargs={"indexpath": ""}):
        try:
            for var in ds.data_vars:
                found.add(var)
                fout = archive.nc_path(root, kind, var, year, month)
                if os.path.exists(fout) and os.path.getsize(fout) > 0:
                    continue
                # compute(): a copy, not cached in ds (load() would keep every
                # variable of the group in memory)
                da = to_valid_time(ds[var].compute())
                check_times(da.sizes["valid_time"], var, kind, year, month, times)
                da.attrs = {k: v for k, v in ds[var].attrs.items() if k != "coordinates"}
                da.encoding.pop("coordinates", None)
                out = da.to_dataset(name=var)
                out.attrs = dict(ds.attrs)
                out.attrs["history"] = (f"converted from {os.path.basename(fgrib)} "
                                        f"by gradpop.era5")
                out["valid_time"].attrs.update(standard_name="time", long_name="time",
                                               axis="T")
                os.makedirs(os.path.dirname(fout), exist_ok=True)
                out.to_netcdf(fout + ".part", encoding=encoding(var, out.coords))
                os.replace(fout + ".part", fout)
                written.append(f"{var}({out.sizes['valid_time']})")
                del da, out
        finally:
            ds.close()
    nfound = sum(os.path.exists(archive.nc_path(root, kind, v, year, month))
                 for v in found)
    if nfound < nvars:
        raise ValueError(f"only {nfound} of {nvars} variables in GRIB/NetCDF")
    return written
