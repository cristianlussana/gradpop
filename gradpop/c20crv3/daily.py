"""20CRv3 daily files (0606, 1818, 0000) from the 6-hourly files, NORA3 conventions.

Source (read only): <archive>/6h/<sfc|pl>/<name>/<YYYY>/20crv3_6h_<kind>_<name>_<YYYYMM>.nc
(gradpop.c20crv3.sixh: NORA3 names and units, stamps 00/06/12/18 of the month).
Output (shared engine gradpop.post.daily, as ERA5):
  <archive>/daily/<def>/<sfc|pl>/YYYY/20crv3_daily_<def>_<kind>_YYYYMM.nc

Rules as ERA5/NORA3: t2m mean4; mx2t max4; mn2t min4; tp, ssrd, strd, e, slhf,
sshf sum; wdir10 from the daily mean wind; all other fields trapezoidal.
Derived at every 6-hourly stamp: si10 (from u10, v10), r on pressure levels
(from q, t, p). Pressure levels 300..1000 hPa (9, incl. 975).

  python3 -m gradpop.c20crv3.daily --year 1950 [--months 1 2] [--defs 0606] [--kinds sfc]
  qsub sge/run_20crv3_daily.sh       # one task per year, 1836..2015
Existing daily files are skipped unless --overwrite. Never writes to /tmp.
"""
from __future__ import annotations

import argparse
import os
import resource
import sys
import time

import netCDF4
import numpy as np

from gradpop import paths
from gradpop.c20crv3 import catalog
from gradpop.c20crv3.download import CITATION, DEFAULT_ARCHIVE
from gradpop.c20crv3.sixh import sixh_path
from gradpop.domain import BIGEU
from gradpop.post import daily as D
from gradpop.post import derive as DV
from gradpop.post.daily import OutVar, Product
from gradpop.timeaxis import to_datetime64

TIME_UNITS = "hours since 1900-01-01 00:00:00"
CALENDAR = "proleptic_gregorian"
LEVELS_HPA = sorted(int(x) for x in catalog.PLEV)          # 300 ... 1000, as ERA5


def _si10(a, levels):
    return DV.speed(a[0], a[1])


def _r(a, levels):                 # inputs q, t (nlev, ny, nx); levels in hPa
    p = (np.asarray(levels, dtype=np.float64) * 100.0)[:, None, None]
    return DV.rh_from_q(a[0], a[1], p)


_JOIN = ("20CRv3 stream joins on 1 January of years ending in 1 and 6: snow can jump there, "
         "mostly on glacier / Arctic points (gradpop QC, Dec 2026)")
_SEA0 = "0 over open water (PSL gives no value there)"

SFC = [
    OutVar("t2m", "sfc", "mean4", ("t2m",), "K", "Daily mean 2 metre temperature", 14,
           "air_temperature", comment="mean of the 8 three-hourly 20CRv3 values ending in the day"),
    OutVar("mx2t", "sfc", "max4", ("mx2t",), "K", "Daily maximum 2 metre temperature", 14,
           "air_temperature"),
    OutVar("mn2t", "sfc", "min4", ("mn2t",), "K", "Daily minimum 2 metre temperature", 14,
           "air_temperature"),
    OutVar("tp", "sfc", "sum", ("tp",), "kg m-2", "Daily total precipitation", 12,
           "precipitation_amount"),
    OutVar("ssrd", "sfc", "sum", ("ssrd",), "J m-2",
           "Daily surface downwelling shortwave radiation", 12,
           "integral_wrt_time_of_surface_downwelling_shortwave_flux_in_air"),
    OutVar("strd", "sfc", "sum", ("strd",), "J m-2",
           "Daily surface downwelling longwave radiation", 12,
           "integral_wrt_time_of_surface_downwelling_longwave_flux_in_air"),
    OutVar("e", "sfc", "sum", ("e",), "kg m-2",
           "Daily total evaporation (negative = evaporation)", 12, "water_evaporation_amount",
           comment="from the 20CRv3 latent heat flux / 2.501e6 J kg-1; NORA3/ERA5 sign"),
    OutVar("slhf", "sfc", "sum", ("slhf",), "J m-2", "Daily surface latent heat flux", 12,
           "surface_upward_latent_heat_flux", comment="ERA5 sign: positive downward"),
    OutVar("sshf", "sfc", "sum", ("sshf",), "J m-2", "Daily surface sensible heat flux", 12,
           "surface_upward_sensible_heat_flux", comment="ERA5 sign: positive downward"),
    OutVar("msl", "sfc", "trap", ("msl",), "Pa", "Daily mean sea level pressure", 16,
           "air_pressure_at_mean_sea_level"),
    OutVar("sp", "sfc", "trap", ("sp",), "Pa", "Daily mean surface pressure", 16,
           "surface_air_pressure"),
    OutVar("q2m", "sfc", "trap", ("q2m",), "kg kg-1", "Daily mean 2 metre specific humidity", 12,
           "specific_humidity"),
    OutVar("tcc", "sfc", "trap", ("tcc",), "1", "Daily mean total cloud cover", 12,
           "cloud_area_fraction"),
    OutVar("tcwv", "sfc", "trap", ("tcwv",), "kg m-2", "Daily mean total column water vapour", 12,
           "atmosphere_mass_content_of_water_vapor"),
    OutVar("sd", "sfc", "trap", ("sd",), "kg m-2", "Daily mean snow water equivalent", 12,
           "surface_snow_amount", comment=_JOIN),
    OutVar("sde", "sfc", "trap", ("sde",), "m", "Daily mean snow depth", 12,
           "surface_snow_thickness", comment=f"{_SEA0}. {_JOIN}"),
    OutVar("rsn", "sfc", "trap", ("rsn",), "kg m-3", "Daily mean snow density", 12, "snow_density",
           comment="weasd / snod where snow depth >= 1 cm, else 100 kg m-3 (ERA5's no-snow value)"),
    OutVar("snowc", "sfc", "trap", ("snowc",), "%", "Daily mean snow cover", 12,
           "surface_snow_area_fraction", comment=_SEA0),
    OutVar("skt", "sfc", "trap", ("skt",), "K", "Daily mean skin temperature", 14,
           "surface_temperature"),
    OutVar("blh", "sfc", "trap", ("blh",), "m", "Daily mean boundary layer height", 12,
           "atmosphere_boundary_layer_thickness"),
    OutVar("siconc", "sfc", "trap", ("siconc",), "1", "Daily mean sea ice area fraction", 12,
           "sea_ice_area_fraction"),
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
           comment="derived at every 6-hourly stamp from q, t and pressure "
                   "(IFS Tetens formula over water, not clipped)"),
    OutVar("u", "pl", "trap", ("u",), "m s-1", "Daily mean eastward wind", 12, "eastward_wind"),
    OutVar("v", "pl", "trap", ("v",), "m s-1", "Daily mean northward wind", 12, "northward_wind"),
    OutVar("w", "pl", "trap", ("w",), "Pa s-1", "Daily mean vertical velocity (pressure)", 12,
           "lagrangian_tendency_of_air_pressure"),
]

VARIABLES = SFC + PL


class Reader:
    """6-hourly values at given stamps from the 6h files; NaN where a stamp is
    not there. A stamp lives in its own calendar month's file. Pressure levels
    are returned in LEVELS_HPA order (300 ... 1000)."""

    def __init__(self, root):
        self.root = root

    def __call__(self, kind, var, stamps):
        want = np.array([np.datetime64(t, "s") for t in stamps])
        months = sorted({(t.year, t.month) for t in stamps})
        out = None
        for y, m in months:
            f = sixh_path(self.root, kind, var, y, m)
            if not os.path.exists(f):
                continue
            with netCDF4.Dataset(f) as ds:
                t = to_datetime64(ds["time"][:], ds["time"].units)
                hit = np.isin(want, t)
                if not hit.any():
                    continue
                x = ds[var]
                x.set_auto_mask(False)
                pos = np.searchsorted(t, want[hit])
                vals = np.asarray(x[:], dtype=np.float32)[pos]
                if kind == "pl":
                    lev = [int(round(v)) for v in ds["level"][:]]
                    vals = vals[:, [lev.index(L) for L in LEVELS_HPA]]
            if out is None:
                out = np.full((len(stamps),) + vals.shape[1:], np.nan, dtype=np.float32)
            out[hit] = vals
        if out is None:
            raise FileNotFoundError(f"no 6-hourly {kind} files for {var} around "
                                    f"{stamps[0]:%Y-%m} under {self.root}/6h")
        return out


def grid(root):
    f = sixh_path(root, "sfc", "t2m", 1950, 1)
    if not os.path.exists(f):
        cands = sorted(d for d in os.listdir(os.path.join(root, "6h", "sfc", "t2m")))
        y = int(cands[0])
        f = sixh_path(root, "sfc", "t2m", y, 1)
    with netCDF4.Dataset(f) as ds:
        return (np.asarray(ds["latitude"][:], dtype=np.float64),
                np.asarray(ds["longitude"][:], dtype=np.float64))


def product(root=None, lat=None, lon=None):
    root = root or DEFAULT_ARCHIVE
    if lat is None or lon is None:
        lat, lon = grid(root)
    return Product(
        prefix="20crv3", title="20CRv3 (ensemble mean)", variables=VARIABLES, read=Reader(root),
        reference={"sfc": "t2m", "pl": "t"}, latitude=lat, longitude=lon,
        levels_hpa=LEVELS_HPA, time_units=TIME_UNITS, calendar=CALENDAR,
        global_attrs={
            "source": "NOAA-CIRES-DOE Twentieth Century Reanalysis version 3 (20CRv3), ensemble "
                      f"mean; 6-hourly files of {root}/6h (gradpop.c20crv3.sixh) from the "
                      "3-hourly PSL files",
            "references": CITATION,
            "stream_joins": _JOIN,
            "wind_convention": "u/v are eastward/northward components; wind direction is the "
                               "direction the wind blows FROM, clockwise from true north",
            "domain": f"bigeu box {BIGEU.north}N-{BIGEU.south}N, {abs(BIGEU.west)}W-{BIGEU.east}E, "
                      "regular 1 deg lat-lon grid (56 x 96)",
            "units_note": "names and units as the NORA3 daily datasets (extras with ERA5 names); "
                          "not available in 20CRv3: fg10, sf, cp, ro",
        })


def daily_root(root=None):
    return os.path.join(root or DEFAULT_ARCHIVE, "daily")


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--year", type=int)
    g.add_argument("--task", type=int, help="SGE task: 1 = 1836 ... 180 = 2015")
    ap.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--defs", nargs="*", default=["0606", "1818", "0000"],
                    choices=["0606", "1818", "0000"])
    ap.add_argument("--kinds", nargs="*", default=["sfc", "pl"], choices=["sfc", "pl"])
    ap.add_argument("--archive-root", default=DEFAULT_ARCHIVE, help="source (6h/) and default output")
    ap.add_argument("--out", help="output root (default <archive-root>/daily)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    year = a.year if a.year is not None else catalog.FIRST_YEAR + a.task - 1
    if not catalog.FIRST_YEAR <= year <= catalog.LAST_YEAR:
        print(f"year {year} outside {catalog.FIRST_YEAR}..{catalog.LAST_YEAR}", file=sys.stderr)
        return 2
    out = a.out or daily_root(a.archive_root)
    if paths.is_tmp(out) or paths.is_tmp(a.archive_root):
        print("never write to /tmp: give an output folder on Lustre", file=sys.stderr)
        return 2

    t0 = time.time()
    log(f"20CRv3 daily {year}: months {a.months}, defs {' '.join(a.defs)}, kinds {' '.join(a.kinds)}, "
        f"source {a.archive_root}/6h, out {out}")
    prod = product(a.archive_root)
    failed = []
    for m in a.months:
        try:
            D.run_month(prod, out, year, m, a.defs, a.kinds, a.overwrite, log=log)
        except Exception as e:                        # report and go on
            failed.append(m)
            log(f"{year:04d}-{m:02d}: FAILED: {e!r}")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    log(f"{year}: done in {time.time() - t0:.0f} s, peak memory {peak:.0f} MB, "
        f"failed months {failed or 'none'}")
    code = 1 if failed else 0
    print(f"exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
