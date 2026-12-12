"""Production variable list for the 20CRv3 bigeu archive (ensemble mean).

Decided 12 Dec 2026 (snod added the same day). 21 surface fields, 6 pressure-level fields on 9 levels,
2 constant fields. Spread: separate later run.

Each entry gives the PSL file prefix, candidate PSL folders (without SI/MO;
the first that exists is used, see download.resolve), the netCDF variable
name, and the kind: inst (instantaneous) or accum/mean/max/min over the
3-h interval. Interval fields are END-labelled at PSL (psl.INTERVAL_LABEL).
File names and kinds are confirmed with the dry run
(python3 -m gradpop.c20crv3.download --dry-run --year 1950).

land_only: PSL gives no value over open sea for these fields (1940 run,
12 Dec 2026: snowc has a fixed mask of 3053 of the 5376 box points; snod is
defined over land and sea ice, so its missing count varies with the season).
Their NaNs are expected; they are filled only in later products.
"""
from __future__ import annotations

from dataclasses import dataclass

from gradpop.c20crv3.psl import PLEV, stream

FIRST_YEAR = 1836
LAST_YEAR = 2015
# Released production streams: 1836-1840, 1841-1845, ..., 2011-2015
# (each started in Sep of the year before the 16-month spin-up ended).
STREAM_BLOCK_YEARS = 5


@dataclass(frozen=True)
class Var:
    key: str             # name in our archive (folder and file names)
    kind_dir: str        # 'sfc', 'plev' or 'const'
    prefix: str          # PSL file prefix, e.g. 'air.2m'
    groups: tuple        # candidate PSL folders without SI/MO
    ncvar: str           # variable name inside the PSL file
    kind: str            # inst | accum | mean | max | min
    note: str = ""
    land_only: bool = False   # no value over open sea (NaN), as delivered by PSL

    @property
    def levels(self):
        return PLEV if self.kind_dir == "plev" else None


SFC = [
    Var("air2m",   "sfc", "air.2m",      ("2m",),          "air",    "inst", "2 m temperature (K)"),
    Var("tmax2m",  "sfc", "tmax.2m",     ("2m",),          "tmax",   "max",  "max 2 m temperature over 3 h (K)"),
    Var("tmin2m",  "sfc", "tmin.2m",     ("2m",),          "tmin",   "min",  "min 2 m temperature over 3 h (K)"),
    Var("shum2m",  "sfc", "shum.2m",     ("2m",),          "shum",   "inst", "2 m specific humidity (kg/kg)"),
    Var("uwnd10m", "sfc", "uwnd.10m",    ("10m",),         "uwnd",   "inst", "10 m eastward wind (m/s)"),
    Var("vwnd10m", "sfc", "vwnd.10m",    ("10m",),         "vwnd",   "inst", "10 m northward wind (m/s)"),
    Var("apcp",    "sfc", "apcp",        ("accums",),      "apcp",   "accum", "total precipitation over 3 h (kg/m2)"),
    Var("weasd",   "sfc", "weasd",       ("accums",),      "weasd",  "inst", "snow water equivalent (kg/m2)"),
    Var("snod",    "sfc", "snod",        ("accums",),      "snod",   "inst", "snow depth (m); density = weasd/snod",
        land_only=True),
    Var("dswrf",   "sfc", "dswrf.sfc",   ("sfcFlx",),      "dswrf",  "mean", "downward shortwave at surface (W/m2)"),
    Var("dlwrf",   "sfc", "dlwrf.sfc",   ("sfcFlx",),      "dlwrf",  "mean", "downward longwave at surface (W/m2)"),
    Var("lhtfl",   "sfc", "lhtfl",       ("sfcFlx",),      "lhtfl",  "mean", "latent heat flux (W/m2)"),
    Var("shtfl",   "sfc", "shtfl",       ("sfcFlx",),      "shtfl",  "mean", "sensible heat flux (W/m2)"),
    Var("prmsl",   "sfc", "prmsl",       ("misc", "sfc"),  "prmsl",  "inst", "pressure reduced to MSL (Pa)"),
    Var("pres",    "sfc", "pres.sfc",    ("sfc",),         "pres",   "inst", "surface pressure (Pa)"),
    Var("tcdc",    "sfc", "tcdc.eatm",   ("misc", "sfc"),  "tcdc",   "inst", "total cloud cover (%)"),
    Var("pr_wtr",  "sfc", "pr_wtr.eatm", ("misc", "sfc"),  "pr_wtr", "inst", "precipitable water (kg/m2)"),
    Var("skt",     "sfc", "skt",         ("sfc",),         "skt",    "inst", "skin temperature (K)"),
    Var("snowc",   "sfc", "snowc",       ("sfc",),         "snowc",  "inst", "snow cover (%)",
        land_only=True),
    Var("hpbl",    "sfc", "hpbl",        ("sfc",),         "hpbl",   "inst", "boundary-layer height (m)"),
    Var("icec",    "sfc", "icec",        ("sfc",),         "icec",   "inst", "sea-ice concentration (0-1)"),
]

PLEVV = [
    Var("air",   "plev", "air",   ("prs",), "air",   "inst", "temperature (K)"),
    Var("hgt",   "plev", "hgt",   ("prs",), "hgt",   "inst", "geopotential height (m)"),
    Var("shum",  "plev", "shum",  ("prs",), "shum",  "inst", "specific humidity (kg/kg)"),
    Var("uwnd",  "plev", "uwnd",  ("prs",), "uwnd",  "inst", "eastward wind (m/s)"),
    Var("vwnd",  "plev", "vwnd",  ("prs",), "vwnd",  "inst", "northward wind (m/s)"),
    Var("omega", "plev", "omega", ("prs",), "omega", "inst", "vertical velocity (Pa/s)"),
]

CONST = [
    Var("hgt_sfc", "const", "hgt.sfc", ("timeInvariantSI", "timeInvariantMO", "timeInvariant"),
        "hgt", "inst", "surface geopotential height (m)"),
    Var("land", "const", "land", ("timeInvariantSI", "timeInvariantMO", "timeInvariant"),
        "land", "inst", "land-sea mask"),
]

ALL = SFC + PLEVV + CONST
BY_KEY = {v.key: v for v in ALL}
KINDS = {"sfc": SFC, "plev": PLEVV, "const": CONST}


def candidate_relpaths(v: Var, year=None):
    """Relative PSL paths to try, in order."""
    if v.kind_dir == "const":
        return [f"{g}/{v.prefix}.nc" for g in v.groups]
    s = stream(year)
    return [f"{g}{s}/{v.prefix}.{year:04d}.nc" for g in v.groups]


def task_years():
    """Years in task order: 1940..2015 (ERA5 overlap) first, then 1939..1836."""
    return list(range(1940, LAST_YEAR + 1)) + list(range(1939, FIRST_YEAR - 1, -1))


def year_for_task(task_id: int) -> int:
    years = task_years()
    if not 1 <= task_id <= len(years):
        raise ValueError(f"task id {task_id} outside 1..{len(years)}")
    return years[task_id - 1]


def task_for_year(year: int) -> int:
    return task_years().index(year) + 1


def production_stream(year: int) -> str:
    """Released stream block of a year, e.g. 1953 -> '1951-1955'."""
    if year < FIRST_YEAR:
        return "experimental (before 1836)"
    a = FIRST_YEAR + STREAM_BLOCK_YEARS * ((year - FIRST_YEAR) // STREAM_BLOCK_YEARS)
    return f"{a}-{a + STREAM_BLOCK_YEARS - 1}"


def kind_hint(long_name: str):
    """Kind suggested by a PSL long_name, or None if it says nothing clear.

    Snow on the ground is a state, although PSL calls it "accumulated"
    ("3-hourly accumulated Snow Depth", "Water Equiv. of Accum. Snow Depth"),
    so snow-depth names give no hint.
    """
    s = (long_name or "").lower()
    if "snow depth" in s:
        return None
    if "accumulat" in s:
        return "accum"
    if "maximum" in s:
        return "max"
    if "minimum" in s:
        return "min"
    if "average" in s or " ave " in f" {s} " or "3-hourly mean" in s:
        return "mean"
    return None
