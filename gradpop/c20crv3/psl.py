"""Where 20CRv3 files live at NOAA PSL and how to fetch them.

PSL serves the ensemble mean (and spreads) on a regular 1° grid, 360 x 181,
lat 90 -> -90, lon 0..359, one file per variable and year:
    <group><SI|MO>/<prefix>.<YYYY>.nc
SI (SODAsi.3 SST) for years <= 1980, MO (HadISST2.2 SST) for years >= 1981.

Time labels of interval fields (accum/mean/max/min): END of the 3-h interval,
i.e. the value at T covers (T-3h, T], as ERA5. Measured in step 0 (11 Dec 2026)
against ERA5: dswrf r = 0.97 at lag -3 h vs 0.64 at 0 h, July 1950. The files'
`coordinate_defines = "start"` attribute is boilerplate (instantaneous air.2m
carries it too) and is ignored.
"""
from __future__ import annotations

import os
import time
import urllib.error
import urllib.parse
import urllib.request

THREDDS = "https://psl.noaa.gov/thredds"
DATASET_PATH = "Datasets/20thC_ReanV3"
HTTPS_BASE = "https://downloads.psl.noaa.gov/Projects/20CRv3"
USER_AGENT = "gradpop/0.1 (MET Norway)"

LAST_SI_YEAR = 1980

# key -> (group without SI/MO, file prefix, netCDF variable, kind)
# kind: inst = instantaneous; accum/mean/max/min = over the 3-h interval
FILES = {
    "apcp":    ("accums", "apcp", "apcp", "accum"),
    "acpcp":   ("accums", "acpcp", "acpcp", "accum"),
    "dswrf":   ("sfcFlx", "dswrf.sfc", "dswrf", "mean"),
    "dlwrf":   ("sfcFlx", "dlwrf.sfc", "dlwrf", "mean"),
    "t2m":     ("2m", "air.2m", "air", "inst"),
    "tmax2m":  ("2m", "tmax.2m", "tmax", "max"),
    "tmin2m":  ("2m", "tmin.2m", "tmin", "min"),
    "air_prs": ("prs", "air", "air", "inst"),
    "hgt_prs": ("prs", "hgt", "hgt", "inst"),
}

# Pressure levels kept for bigeu (hPa): the 8 ERA5 levels plus 975 (decided 12 Dec 2026)
PLEV = [1000, 975, 950, 925, 900, 850, 700, 500, 300]

# Label of interval fields at PSL (measured, see module docstring)
INTERVAL_LABEL = "end"
STEP_HOURS = 3


def stream(year: int) -> str:
    return "SI" if year <= LAST_SI_YEAR else "MO"


def relpath(key: str, year: int, spread: bool = False) -> str:
    group, prefix, _, _ = FILES[key]
    p = f"{group}{stream(year)}/{prefix}.{year:04d}.nc"
    return f"spreads/{p}" if spread else p


def varname(key: str) -> str:
    return FILES[key][2]


def kind(key: str) -> str:
    return FILES[key][3]


def label(key: str):
    """'end' for interval fields, None for instantaneous ones."""
    return None if kind(key) == "inst" else INTERVAL_LABEL


def opendap_url(key, year, spread=False):
    return f"{THREDDS}/dodsC/{DATASET_PATH}/{relpath(key, year, spread)}"


def ncss_base(key, year, spread=False):
    return f"{THREDDS}/ncss/grid/{DATASET_PATH}/{relpath(key, year, spread)}"


def https_url(key, year, spread=False):
    # whole files: spreads live under Projects/20CRv3/spreads/<group>/
    return f"{HTTPS_BASE}/{relpath(key, year, spread)}"


def iso(t) -> str:
    """datetime64 -> 'YYYY-MM-DDTHH:MM:SSZ'."""
    return str(t.astype("datetime64[s]")) + "Z"


def ncss_url(key, year, bbox, t_first, t_last, accept="netcdf4-classic",
             spread=False):
    """NetCDF Subset Service request URL.

    bbox: dict north/south/west/east. t_first/t_last: datetime64, inclusive.
    No vertCoord: NCSS returns all levels (it takes a single level only).
    """
    q = dict(var=varname(key), north=bbox["north"], south=bbox["south"],
             west=bbox["west"], east=bbox["east"], horizStride=1,
             time_start=iso(t_first), time_end=iso(t_last), accept=accept)
    return ncss_base(key, year, spread) + "?" + urllib.parse.urlencode(q)


class FetchError(RuntimeError):
    pass


def fetch(url, dest, retries=4, backoff=15.0, timeout=900, chunk=1 << 20):
    """Download url to dest (atomic rename). Returns (bytes, seconds).

    Retries on HTTP 429/5xx and network errors with linear back-off;
    raises FetchError on 4xx (bad request) or when retries are used up.
    """
    tmp = dest + ".part"
    last = None
    for attempt in range(1, retries + 1):
        t0 = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                n = 0
                while True:
                    buf = r.read(chunk)
                    if not buf:
                        break
                    f.write(buf)
                    n += len(buf)
            os.replace(tmp, dest)
            return n, time.time() - t0
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.reason}"
            body = ""
            try:
                body = e.read(500).decode("utf-8", "replace")
            except Exception:
                pass
            if e.code not in (429, 500, 502, 503, 504):
                raise FetchError(f"{last} for {url}\n{body}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = repr(e)
        if os.path.exists(tmp):
            os.remove(tmp)
        if attempt < retries:
            time.sleep(backoff * attempt)
    raise FetchError(f"giving up after {retries} attempts ({last}) for {url}")
