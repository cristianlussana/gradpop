"""20CRv3: 3-hourly archive -> 6-hourly files with NORA3 names and units.

Source (read only): nc/<sfc|plev>/<key>/<YYYY>/20crv3_<kind>_<key>_<YYYYMM>.nc,
3-hourly stamps 00..21 UTC of the month; interval fields labelled by the END
of their 3-h interval (T-3h, T].
Output:
  6h/<sfc|pl>/<name>/<YYYY>/20crv3_6h_<kind>_<name>_<YYYYMM>.nc
  stamps 00/06/12/18 UTC of the days of the month (for every variable);
  period fields cover (T-6h, T] and have time_bnds; instantaneous fields are
  the value at T. Names and units as NORA3 / ERA5 (extras with ERA5 names).

Rules from the two 3-hourly values at T-3h and T:
  inst   value at T
  mean2  mean of the two      (t2m: mean of the instantaneous values T-3h and T;
                               fluxes: mean of two 3-h means)
  sum2   sum of the two       (tp: two 3-h amounts)
  max2 / min2                 (mx2t, mn2t)
At 00 UTC on the 1st, T-3h lies in the previous month's file; at 1836-01-01
00 UTC it does not exist, so period fields are missing at that one stamp.

snod (-> sde) and snowc have no value over open water (land / sea-ice only
fields at PSL): set to 0 there (no snow on open water). rsn = weasd / snod
where snow depth >= 1 cm, else 100 kg m-3 (ERA5's value where there is no snow).

Usage (PPI, repo folder, module Python):
    python3 -m gradpop.c20crv3.sixh --year 1950 [--vars t2m tp] [--overwrite]
    qsub sge/run_20crv3_6h.sh          # one task per year, 1836..2015
Existing monthly files are skipped unless --overwrite. Never writes to /tmp.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import socket
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

import netCDF4
import numpy as np

from gradpop import __version__, paths
from gradpop.c20crv3 import catalog
from gradpop.c20crv3.download import CITATION, DEFAULT_ARCHIVE, month_path
from gradpop.domain import BIGEU
from gradpop.ncio import write_box
from gradpop.timeaxis import month_bounds, to_datetime64

G = 9.80665                    # m s-2
LV = 2.501e6                   # J kg-1, latent heat of vaporisation at 0 degC
S6 = 21600.0                   # seconds in 6 h
RSN_NO_SNOW = 100.0            # kg m-3, ERA5 snow density where there is no snow
SNOD_MIN = 0.01                # m: snow density only where snow depth >= 1 cm
H3 = np.timedelta64(3 * 3600, "s")
RULES = ("inst", "mean2", "sum2", "max2", "min2")


@dataclass(frozen=True)
class Out6:
    """One 6-hourly output variable.

    inputs: archive keys; each is first turned into 6-hourly values with `rule`,
    then `post(list_of_arrays)` gives the output (None = the first input).
    """
    name: str
    kind: str                  # 'sfc' or 'pl'
    inputs: tuple
    rule: str
    units: str
    long_name: str
    standard_name: str = ""
    post: Optional[Callable] = None
    comment: str = ""

    @property
    def period(self):
        return self.rule != "inst"


def _scale(f):
    return lambda a: (a[0] * np.float32(f)).astype(np.float32)


def _sde(a):
    return np.where(np.isfinite(a[0]), a[0], 0.0).astype(np.float32)


def _snowc(a):
    return np.where(np.isfinite(a[0]), a[0], 0.0).astype(np.float32)


def _rsn(a):
    weasd, snod = a
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(snod) & (snod >= SNOD_MIN)
        r = np.where(ok, weasd / np.where(ok, snod, 1.0), RSN_NO_SNOW)
    return r.astype(np.float32)


def _tcc(a):
    return np.clip(a[0] / np.float32(100.0), 0.0, 1.0).astype(np.float32)


def _e(a):          # lhtfl: 6-h mean latent heat flux, positive upward (to the atmosphere)
    return (-a[0] * np.float32(S6 / LV)).astype(np.float32)


_FLUX = "6-h mean flux x 21600 s"
_SEA0 = "0 over open water, where PSL gives no value (land / sea-ice only field)"

SFC = [
    Out6("t2m", "sfc", ("air2m",), "mean2", "K", "2 metre temperature, 6-hour mean", "air_temperature",
         comment="mean of the instantaneous 20CRv3 values at T-3h and T"),
    Out6("mx2t", "sfc", ("tmax2m",), "max2", "K", "Maximum 2 metre temperature in the 6 hours",
         "air_temperature"),
    Out6("mn2t", "sfc", ("tmin2m",), "min2", "K", "Minimum 2 metre temperature in the 6 hours",
         "air_temperature"),
    Out6("tp", "sfc", ("apcp",), "sum2", "kg m-2", "Total precipitation in the 6 hours",
         "precipitation_amount", comment="sum of two 20CRv3 3-h accumulations (apcp)"),
    Out6("ssrd", "sfc", ("dswrf",), "mean2", "J m-2",
         "Surface downwelling shortwave radiation in the 6 hours",
         "integral_wrt_time_of_surface_downwelling_shortwave_flux_in_air", _scale(S6),
         comment=f"dswrf {_FLUX}"),
    Out6("strd", "sfc", ("dlwrf",), "mean2", "J m-2",
         "Surface downwelling longwave radiation in the 6 hours",
         "integral_wrt_time_of_surface_downwelling_longwave_flux_in_air", _scale(S6),
         comment=f"dlwrf {_FLUX}"),
    Out6("e", "sfc", ("lhtfl",), "mean2", "kg m-2",
         "Evaporation in the 6 hours (negative = evaporation)", "water_evaporation_amount", _e,
         comment=f"-lhtfl {_FLUX} / {LV:g} J kg-1 (latent heat of vaporisation everywhere, also "
                 "over snow and ice); NORA3/ERA5 sign: negative = evaporation"),
    Out6("slhf", "sfc", ("lhtfl",), "mean2", "J m-2", "Surface latent heat flux in the 6 hours",
         "surface_upward_latent_heat_flux", _scale(-S6),
         comment=f"-lhtfl {_FLUX}; ERA5 sign: positive downward (into the surface)"),
    Out6("sshf", "sfc", ("shtfl",), "mean2", "J m-2", "Surface sensible heat flux in the 6 hours",
         "surface_upward_sensible_heat_flux", _scale(-S6),
         comment=f"-shtfl {_FLUX}; ERA5 sign: positive downward (into the surface)"),
    Out6("msl", "sfc", ("prmsl",), "inst", "Pa", "Mean sea level pressure",
         "air_pressure_at_mean_sea_level"),
    Out6("sp", "sfc", ("pres",), "inst", "Pa", "Surface pressure", "surface_air_pressure"),
    Out6("q2m", "sfc", ("shum2m",), "inst", "kg kg-1", "2 metre specific humidity",
         "specific_humidity"),
    Out6("tcc", "sfc", ("tcdc",), "inst", "1", "Total cloud cover", "cloud_area_fraction", _tcc,
         comment="tcdc / 100, clipped to 0..1 (PSL packing gives up to 100.5 %)"),
    Out6("tcwv", "sfc", ("pr_wtr",), "inst", "kg m-2", "Total column water vapour",
         "atmosphere_mass_content_of_water_vapor"),
    Out6("sd", "sfc", ("weasd",), "inst", "kg m-2", "Snow water equivalent", "surface_snow_amount"),
    Out6("sde", "sfc", ("snod",), "inst", "m", "Snow depth", "surface_snow_thickness", _sde,
         comment=_SEA0),
    Out6("rsn", "sfc", ("weasd", "snod"), "inst", "kg m-3", "Snow density", "snow_density", _rsn,
         comment=f"weasd / snod where snow depth >= {SNOD_MIN:g} m, else {RSN_NO_SNOW:g} kg m-3 "
                 "(ERA5's value where there is no snow)"),
    Out6("snowc", "sfc", ("snowc",), "inst", "%", "Snow cover", "surface_snow_area_fraction", _snowc,
         comment=_SEA0),
    Out6("skt", "sfc", ("skt",), "inst", "K", "Skin temperature", "surface_temperature"),
    Out6("blh", "sfc", ("hpbl",), "inst", "m", "Boundary layer height",
         "atmosphere_boundary_layer_thickness"),
    Out6("siconc", "sfc", ("icec",), "inst", "1", "Sea ice area fraction", "sea_ice_area_fraction"),
    Out6("u10", "sfc", ("uwnd10m",), "inst", "m s-1", "10 metre eastward wind", "eastward_wind"),
    Out6("v10", "sfc", ("vwnd10m",), "inst", "m s-1", "10 metre northward wind", "northward_wind"),
]

PL = [
    Out6("z", "pl", ("hgt",), "inst", "m2 s-2", "Geopotential", "geopotential", _scale(G),
         comment=f"geopotential height x {G} m s-2"),
    Out6("t", "pl", ("air",), "inst", "K", "Air temperature", "air_temperature"),
    Out6("q", "pl", ("shum",), "inst", "kg kg-1", "Specific humidity", "specific_humidity"),
    Out6("u", "pl", ("uwnd",), "inst", "m s-1", "Eastward wind", "eastward_wind"),
    Out6("v", "pl", ("vwnd",), "inst", "m s-1", "Northward wind", "northward_wind"),
    Out6("w", "pl", ("omega",), "inst", "Pa s-1", "Vertical velocity (pressure)",
         "lagrangian_tendency_of_air_pressure"),
]

OUT = SFC + PL
BY_NAME = {o.name: o for o in OUT}


# ----------------------------------------------------------------------------
def sixh_path(root, kind, name, year, month):
    return os.path.join(root, "6h", kind, name, f"{year:04d}",
                        f"20crv3_6h_{kind}_{name}_{year:04d}{month:02d}.nc")


def stamps6(year, month):
    t0, t1 = month_bounds(year, month)
    return np.arange(t0, t1, np.timedelta64(6 * 3600, "s"))


def _prev(year, month):
    return (year - 1, 12) if month == 1 else (year, month - 1)


class Source:
    """3-hourly archive values of one key for a month, plus the previous
    month's last stamp (needed at 00 UTC on the 1st)."""

    def __init__(self, root):
        self.root = root

    def _read(self, v, year, month, last_only=False):
        p = month_path(self.root, v, year, month)
        if not os.path.exists(p):
            return None
        with netCDF4.Dataset(p) as ds:
            x = ds[v.key]
            x.set_auto_mask(False)
            d = np.asarray(x[-1:] if last_only else x[:], dtype=np.float32)
            fill = getattr(x, "_FillValue", None)
            if fill is not None and not np.isnan(fill):
                d[d == np.float32(fill)] = np.nan
            t = to_datetime64(ds["time"][-1:] if last_only else ds["time"][:], ds["time"].units)
            lat = np.asarray(ds["latitude"][:], dtype=np.float64)
            lon = np.asarray(ds["longitude"][:], dtype=np.float64)
            lev = np.asarray(ds["level"][:], dtype=np.float64) if "level" in ds.variables else None
        return t, d, lat, lon, lev

    def month(self, key, year, month):
        """(times, data, lat, lon, levels) with the previous month's last stamp
        prepended when it exists. Raises FileNotFoundError if month is absent."""
        v = catalog.BY_KEY[key]
        cur = self._read(v, year, month)
        if cur is None:
            raise FileNotFoundError(month_path(self.root, v, year, month))
        t, d, lat, lon, lev = cur
        py, pm = _prev(year, month)
        prev = self._read(v, py, pm, last_only=True) if py >= catalog.FIRST_YEAR else None
        if prev is not None:
            t = np.concatenate([prev[0], t])
            d = np.concatenate([prev[1], d])
        return t, d, lat, lon, lev


def to6(rule, t3, d3, stamps):
    """6-hourly values at `stamps` from 3-hourly (t3, d3); NaN where a needed
    3-hourly stamp is missing."""
    pos = {int(x): i for i, x in enumerate(t3.astype("datetime64[s]").astype("int64"))}
    out = np.full((len(stamps),) + d3.shape[1:], np.nan, dtype=np.float32)
    for k, T in enumerate(stamps.astype("datetime64[s]")):
        i = pos.get(int(T.astype("int64")))
        if i is None:
            continue
        if rule == "inst":
            out[k] = d3[i]
            continue
        j = pos.get(int((T - H3).astype("int64")))
        if j is None:
            continue
        a, b = d3[j], d3[i]
        if rule == "mean2":
            out[k] = 0.5 * (a + b)
        elif rule == "sum2":
            out[k] = a + b
        elif rule == "max2":
            out[k] = np.fmax(a, b)
        elif rule == "min2":
            out[k] = np.fmin(a, b)
        else:
            raise ValueError(rule)
    return out


def global_attrs(o: Out6, year, month):
    return {
        "title": f"20CRv3 ensemble mean, 6-hourly {o.name}, bigeu box",
        "source": "NOAA-CIRES-DOE Twentieth Century Reanalysis version 3 (20CRv3), ensemble mean, "
                  "3-hourly files of NOAA PSL cut to the bigeu box (archive nc/), aggregated to "
                  "6-hourly by gradpop.c20crv3.sixh",
        "inputs": ", ".join(o.inputs),
        "aggregation": {"inst": "value at T",
                        "mean2": "mean of the 3-hourly values at T-3h and T",
                        "sum2": "sum of the 3-hourly values at T-3h and T",
                        "max2": "maximum of the 3-hourly values at T-3h and T",
                        "min2": "minimum of the 3-hourly values at T-3h and T"}[o.rule],
        "time_convention": ("value at T covers (T-6h, T] (labelled by the end, time_bnds)"
                            if o.period else "instantaneous value at T"),
        "production_stream": catalog.production_stream(year),
        "stream_joins": "20CRv3 was produced in 5-year streams joined on 1 January of years "
                        "ending in 1 and 6; snow (sd, sde) can jump there (gradpop QC, Dec 2026)",
        "domain": f"bigeu box {BIGEU.north}N-{BIGEU.south}N, {abs(BIGEU.west)}W-{BIGEU.east}E, "
                  "regular 1 deg lat-lon grid (56 x 96)",
        "names_units": "names and units as the NORA3 / ERA5 products (extras with ERA5 names)",
        "citation": CITATION,
        "software": f"gradpop {__version__} on {socket.gethostname()}",
    }


def process_month(o: Out6, root, year, month, src: Source, overwrite=False, log=print):
    out = sixh_path(root, o.kind, o.name, year, month)
    if os.path.exists(out) and not overwrite:
        return "skipped"
    stamps = stamps6(year, month)
    arrays, lat = [], None
    for key in o.inputs:
        t3, d3, lat, lon, lev = src.month(key, year, month)
        arrays.append(to6(o.rule, t3, d3, stamps))
        del d3
    data = o.post(arrays) if o.post is not None else arrays[0]
    attrs = {"units": o.units, "long_name": o.long_name}
    if o.standard_name:
        attrs["standard_name"] = o.standard_name
    if o.comment:
        attrs["comment"] = o.comment
    res = dict(data=np.asarray(data, dtype=np.float32), times=stamps, lat=lat, lon=lon,
               levels=lev, attrs=attrs)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_box(out, res, o.name, "accum" if o.period else "inst",
              label="end" if o.period else None, global_attrs=global_attrs(o, year, month),
              step_hours=6.0)
    nnan = int(np.isnan(res["data"]).sum())
    return f"written ({nnan} missing)" if nnan else "written"


def select(names):
    if not names:
        return list(OUT)
    bad = [n for n in names if n not in BY_NAME]
    if bad:
        raise SystemExit(f"unknown 6-hourly variable(s) {bad}; known: {', '.join(BY_NAME)}")
    return [BY_NAME[n] for n in names]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--year", type=int)
    g.add_argument("--task", type=int, help="SGE task: 1 = 1836 ... 180 = 2015")
    ap.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--vars", nargs="+", help="output names (default: all)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--archive-root", default=DEFAULT_ARCHIVE)
    args = ap.parse_args(argv)
    if paths.is_tmp(args.archive_root):
        print("never write to /tmp: give an --archive-root on Lustre", file=sys.stderr)
        return 2
    year = args.year if args.year is not None else catalog.FIRST_YEAR + args.task - 1
    if not catalog.FIRST_YEAR <= year <= catalog.LAST_YEAR:
        print(f"year {year} outside {catalog.FIRST_YEAR}..{catalog.LAST_YEAR}", file=sys.stderr)
        return 2
    outs = select(args.vars)
    print(f"gradpop {__version__} 20CRv3 6-hourly  year {year}  {len(outs)} variable(s)  "
          f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  host={socket.gethostname()}", flush=True)
    src = Source(args.archive_root)
    failed, t_start = [], time.time()
    counts = {}
    for o in outs:
        for m in args.months:
            tag = f"{o.kind}/{o.name} {year}-{m:02d}"
            try:
                r = process_month(o, args.archive_root, year, m, src, args.overwrite)
            except Exception as exc:              # report and go on
                failed.append(tag)
                print(f"FAILED {tag}: {type(exc).__name__}: {exc}", flush=True)
                continue
            counts[r.split(" ")[0]] = counts.get(r.split(" ")[0], 0) + 1
            if r != "skipped":
                print(f"  {tag}: {r}", flush=True)
    print(f"summary: {counts}, failed {len(failed)}, {time.time() - t_start:.0f} s")
    for f in failed:
        print(f"  FAILED {f}")
    code = 1 if failed else 0
    print(f"exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
