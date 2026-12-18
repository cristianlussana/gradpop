"""ERA5 daily products (0606, 1818, 0000), as close as possible to NORA3.

Source (read only): the 6-hourly files of the ERA5 archive
  6h/sfc/<var>/<YYYY>/era5_6h_<var>_<YYYYMM>.nc     surface, stamps T cover (T-6h, T]
  nc/plev/<var>/<YYYY>/era5_plev_<var>_<YYYYMM>.nc  pressure levels at 00/06/12/18 UTC
  nc/const/era5_const_lsm.nc                         grid (latitude, longitude)
Output:
  daily/<def>/<sfc|pl>/YYYY/era5_daily_<def>_<kind>_YYYYMM.nc

Same names and units as NORA3 for the same variables (accumulated amounts
and snow water equivalent in kg m-2 = ERA5 metres x 1000); NORA3's daily
rules and mantissa bits. Derived as in NORA3: q2m (from ERA5 d2m and sp),
si10 and wdir10 (from u10, v10), r on pressure levels (from q, t, p).
ERA5 extras: cp, ro, rsn; q and cc on pressure levels; 8 levels.
Not produced: es (not downloaded), w (decided 18 Dec 2026), lsp (= tp - cp),
d2m (q2m and sp carry it).
"""
from __future__ import annotations

import os

import numpy as np

from .. import paths
from ..domain import BIGEU
from ..post import derive as DV
from ..post.daily import OutVar, Product
from . import archive, catalog

TIME_UNITS = "hours since 1900-01-01 00:00:00"
CALENDAR = "proleptic_gregorian"
LEVELS_HPA = [int(x) for x in sorted(catalog.PLEV_LEVELS, key=int)]   # 300 ... 1000
KG = 1000.0                       # m (of water) -> kg m-2


def _q2m(a, levels):              # inputs d2m, sp
    return DV.q_from_dewpoint(a[0], a[1])


def _si10(a, levels):             # inputs u10, v10
    return DV.speed(a[0], a[1])


def _r(a, levels):                # inputs q, t (nlev, ny, nx); levels in hPa
    p = (np.asarray(levels, dtype=np.float64) * 100.0)[:, None, None]
    return DV.rh_from_q(a[0], a[1], p)


_NOTE_KG = "ERA5 value in m of water equivalent x 1000 (kg m-2, as NORA3)"
_SIGN_E = ("ERA5 sign convention: negative = evaporation, positive = condensation "
           "(same as NORA3 e)")

SFC = [
    OutVar("t2m", "sfc", "mean4", ("t2m",), "K", "Daily mean 2 metre temperature", 14,
           "air_temperature"),
    OutVar("mx2t", "sfc", "max4", ("mx2t",), "K", "Daily maximum 2 metre temperature", 14,
           "air_temperature"),
    OutVar("mn2t", "sfc", "min4", ("mn2t",), "K", "Daily minimum 2 metre temperature", 14,
           "air_temperature"),
    OutVar("fg10", "sfc", "max4", ("fg10",), "m s-1", "Daily maximum 10 metre wind gust", 12,
           "wind_speed_of_gust"),
    OutVar("tp", "sfc", "sum", ("tp",), "kg m-2", "Daily total precipitation", 12,
           "precipitation_amount", KG, comment=_NOTE_KG),
    OutVar("sf", "sfc", "sum", ("sf",), "kg m-2", "Daily snowfall", 12,
           "snowfall_amount", KG, comment=_NOTE_KG),
    OutVar("cp", "sfc", "sum", ("cp",), "kg m-2", "Daily convective precipitation", 12,
           "convective_precipitation_amount", KG, comment=_NOTE_KG),
    OutVar("ssrd", "sfc", "sum", ("ssrd",), "J m-2",
           "Daily surface downwelling shortwave radiation", 12,
           "integral_wrt_time_of_surface_downwelling_shortwave_flux_in_air"),
    OutVar("strd", "sfc", "sum", ("strd",), "J m-2",
           "Daily surface downwelling longwave radiation", 12,
           "integral_wrt_time_of_surface_downwelling_longwave_flux_in_air"),
    OutVar("e", "sfc", "sum", ("e",), "kg m-2",
           "Daily total evaporation (negative = evaporation)", 12,
           "water_evaporation_amount", KG, comment=f"{_NOTE_KG}. {_SIGN_E}"),
    OutVar("ro", "sfc", "sum", ("ro",), "kg m-2", "Daily runoff", 12,
           "runoff_amount", KG, comment=_NOTE_KG),
    OutVar("msl", "sfc", "trap", ("msl",), "Pa", "Daily mean sea level pressure", 16,
           "air_pressure_at_mean_sea_level"),
    OutVar("sp", "sfc", "trap", ("sp",), "Pa", "Daily mean surface pressure", 16,
           "surface_air_pressure"),
    OutVar("q2m", "sfc", "trap", ("d2m", "sp"), "kg kg-1", "Daily mean 2 metre specific humidity",
           12, "specific_humidity", derive=_q2m,
           comment="derived at every 6-hourly stamp from ERA5 2 m dewpoint and surface pressure "
                   "(IFS Tetens formula over water)"),
    OutVar("tcc", "sfc", "trap", ("tcc",), "1", "Daily mean total cloud cover", 12,
           "cloud_area_fraction"),
    OutVar("tcwv", "sfc", "trap", ("tcwv",), "kg m-2", "Daily mean total column water vapour", 12,
           "atmosphere_mass_content_of_water_vapor"),
    OutVar("sd", "sfc", "trap", ("sd",), "kg m-2", "Daily mean snow water equivalent", 12,
           "surface_snow_amount", KG, comment=_NOTE_KG),
    OutVar("rsn", "sfc", "trap", ("rsn",), "kg m-3", "Daily mean snow density", 12,
           "snow_density"),
    OutVar("u10", "sfc", "trap", ("u10",), "m s-1", "Daily mean 10 metre eastward wind", 12,
           "eastward_wind"),
    OutVar("v10", "sfc", "trap", ("v10",), "m s-1", "Daily mean 10 metre northward wind", 12,
           "northward_wind"),
    OutVar("si10", "sfc", "trap", ("u10", "v10"), "m s-1", "Daily mean 10 metre wind speed", 12,
           "wind_speed", derive=_si10,
           comment="mean of the instantaneous 6-hourly speeds (from u10, v10)"),
    OutVar("wdir10", "sfc", "uvdir", ("u10", "v10"), "degree",
           "10 metre wind direction of the daily mean wind (blowing FROM, clockwise from north)",
           12, "wind_from_direction",
           comment="circular: keep out of ML channels; u10 and v10 carry the same information"),
]

PL = [
    OutVar("z", "pl", "trap", ("z",), "m2 s-2", "Daily mean geopotential", 14, "geopotential"),
    OutVar("t", "pl", "trap", ("t",), "K", "Daily mean air temperature", 14, "air_temperature"),
    OutVar("q", "pl", "trap", ("q",), "kg kg-1", "Daily mean specific humidity", 12,
           "specific_humidity"),
    OutVar("r", "pl", "trap", ("q", "t"), "1", "Daily mean relative humidity (fraction)", 12,
           "relative_humidity", derive=_r,
           comment="derived at every 6-hourly stamp from ERA5 q, t and pressure "
                   "(IFS Tetens formula over water, not clipped)"),
    OutVar("u", "pl", "trap", ("u",), "m s-1", "Daily mean eastward wind", 12, "eastward_wind"),
    OutVar("v", "pl", "trap", ("v",), "m s-1", "Daily mean northward wind", 12, "northward_wind"),
    OutVar("cc", "pl", "trap", ("cc",), "1", "Daily mean fraction of cloud cover", 12,
           "cloud_area_fraction_in_atmosphere_layer"),
]

VARIABLES = SFC + PL


def sixh_path(root, kind, var, year, month):
    """Source file of `var` for `month` (kind sfc = 6h/sfc, pl = nc/plev)."""
    if kind == "sfc":
        return os.path.join(root, "6h", "sfc", var, f"{year:04d}",
                            f"era5_6h_{var}_{year:04d}{month:02d}.nc")
    return archive.nc_path(root, "plev", var, year, month)


def _month(t, back=0):
    k = t.year * 12 + t.month - 1 - back
    return k // 12, k % 12 + 1


class Reader:
    """Read 6-hourly ERA5 values at given stamps; NaN where a stamp is not there.

    Each file is opened per read and closed (no growing HDF5 caches).
    """

    def __init__(self, root):
        self.root = root

    def __call__(self, kind, var, stamps):
        import xarray as xr
        want = np.array([np.datetime64(t, "ns") for t in stamps])
        # a stamp can sit in its own month's file or (sfc: day 1 00 UTC) in the previous one
        months = sorted({_month(t, b) for t in stamps for b in (0, 1)})
        out = None
        for y, m in months:
            f = sixh_path(self.root, kind, var, y, m)
            if not os.path.exists(f):
                continue
            with xr.open_dataset(f) as ds:
                da = ds[var]
                tdim = "valid_time" if "valid_time" in da.dims else "time"
                if kind == "pl":
                    da = da.sel(isobaricInhPa=LEVELS_HPA)
                times = da[tdim].values
                hit = np.isin(want, times)
                if not hit.any():
                    continue
                vals = da.sel({tdim: want[hit]}).values.astype(np.float32)
            if out is None:
                out = np.full((len(stamps),) + vals.shape[1:], np.nan, dtype=np.float32)
            out[hit] = vals
        if out is None:
            raise FileNotFoundError(f"no 6-hourly {kind} files for {var} around "
                                    f"{stamps[0]:%Y-%m} under {self.root}")
        return out


def grid(root):
    import xarray as xr
    f = archive.nc_path(root, "const", "lsm", 0, 0)
    with xr.open_dataset(f) as ds:
        return ds.latitude.values.astype(np.float64), ds.longitude.values.astype(np.float64)


def product(root=None, lat=None, lon=None):
    root = root or paths.era5_archive()
    if lat is None or lon is None:
        lat, lon = grid(root)
    return Product(
        prefix="era5", title="ERA5", variables=VARIABLES, read=Reader(root),
        reference={"sfc": "t2m", "pl": "t"}, latitude=lat, longitude=lon,
        levels_hpa=LEVELS_HPA, time_units=TIME_UNITS, calendar=CALENDAR,
        global_attrs={
            "source": f"ERA5 reanalysis (ECMWF / Copernicus C3S), 6-hourly files of {root} "
                      "(6h/sfc from hourly ERA5; nc/plev at 00/06/12/18 UTC)",
            "references": "Hersbach et al. (2020), doi:10.1002/qj.3803; C3S CDS "
                          "doi:10.24381/cds.adbb2d47 (single levels), pressure levels",
            "license": "Copernicus licence: contains modified Copernicus Climate Change Service "
                       "information",
            "wind_convention": "u/v are eastward/northward components; wind direction is the "
                               "direction the wind blows FROM, clockwise from true north",
            "domain": f"bigeu box {BIGEU.north}N-{BIGEU.south}N, {abs(BIGEU.west)}W-{BIGEU.east}E, "
                      "regular 0.25 deg lat-lon grid",
            "units_note": "names and units as the NORA3 daily datasets: accumulated amounts and "
                          "snow water equivalent in kg m-2 (ERA5 m x 1000)",
        })


# SGE task <-> month: task 1 = 1940-01
def task_month(n):
    k = (catalog.FIRST_YEAR * 12) + n - 1
    return k // 12, k % 12 + 1


def month_task(year, month):
    return (year - catalog.FIRST_YEAR) * 12 + month


def daily_root(root=None):
    return os.path.join(root or paths.era5_archive(), "daily")
