"""Download 20CRv3 (ensemble mean, NOAA PSL) for the bigeu box, one year at a time.

For each variable of the year (catalog.SFC / PLEVV / CONST):
  1. skip it if its done marker exists (unless --force);
  2. find the PSL file (HEAD request on the candidate folders);
  3. download the whole yearly file over HTTPS to Lustre scratch (.part until
     complete; size checked against Content-Length);
  4. check it (variable, 3-hourly time axis for the whole year, levels);
  5. cut the bigeu box month by month and write 12 monthly files to the
     archive (native names and units; interval fields end-labelled with
     time_bnds; attributes source, stream, production_stream);
  6. check each monthly file, write the done marker (JSON), delete the
     yearly file.
A failing variable is reported and the next one is tried; the exit code is 1
if anything failed. Rerunning the same year only redoes what is not done.

Usage (PPI, repo folder; normally through sge/run_20crv3.sh):
    python3 -m gradpop.c20crv3.download --year 1950
    python3 -m gradpop.c20crv3.download --year 1950 --dry-run   # names, sizes, metadata
    python3 -m gradpop.c20crv3.download --task 1 --kinds const sfc plev
    python3 -m gradpop.c20crv3.download --print-year --task 77  # -> 1939
Never writes to /tmp.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
import traceback
import urllib.error
import urllib.request

import numpy as np
import netCDF4

from gradpop import __version__, paths
from gradpop.domain import BIGEU
from gradpop.ncio import read_box, write_box
from gradpop.timeaxis import hours_in_month, month_bounds, to_datetime64
from gradpop.c20crv3 import catalog, psl

DEFAULT_ARCHIVE = os.path.join(paths.ARCHIVE_ROOT, "20crv3", "original_bigeu")
CITATION = ("NOAA-CIRES-DOE Twentieth Century Reanalysis Version 3 (Slivinski et al. 2019, "
            "QJRMS, doi:10.1002/qj.3598; dataset doi:10.5065/H93G-WS83). Data provided by "
            "NOAA PSL, Boulder, Colorado, USA, https://psl.noaa.gov")
FREE_MARGIN = 1.2          # need size * margin + 1 GB free on scratch
EPS = 1e-4
LAND_ONLY_NOTE = "NaN over open sea: land / sea-ice only field, as delivered by PSL (not a download error)"


class Log:
    def __init__(self, path=None):
        self.f = None
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.f = open(path, "a")
        self.fails, self.warns = [], []

    def __call__(self, msg=""):
        print(msg, flush=True)
        if self.f:
            self.f.write(msg + "\n")
            self.f.flush()

    def warn(self, msg):
        self.warns.append(msg)
        self(f"  WARNING: {msg}")

    def fail(self, msg):
        self.fails.append(msg)
        self(f"  FAILED: {msg}")

    def close(self):
        if self.f:
            self.f.close()


# ----------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------
def month_path(root, v, year, month):
    return os.path.join(root, "nc", v.kind_dir, v.key, f"{year:04d}",
                        f"20crv3_{v.kind_dir}_{v.key}_{year:04d}{month:02d}.nc")


def const_path(root, v):
    return os.path.join(root, "nc", "const", f"20crv3_const_{v.key}.nc")


def done_path(root, v, year=None):
    if v.kind_dir == "const":
        return os.path.join(root, "done", "const", f"{v.key}.done")
    return os.path.join(root, "done", v.kind_dir, f"{year:04d}", f"{v.key}.done")


def https_url(rel):
    return f"{psl.HTTPS_BASE}/{rel}"


def opendap_url(rel):
    return f"{psl.THREDDS}/dodsC/{psl.DATASET_PATH}/{rel}"


# ----------------------------------------------------------------------------
# remote
# ----------------------------------------------------------------------------
def _range_size(url, timeout=60):
    """Size via GET with 'Range: bytes=0-0' (for servers that refuse HEAD)."""
    req = urllib.request.Request(url, headers={"User-Agent": psl.USER_AGENT, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        cr = r.headers.get("Content-Range")          # 'bytes 0-0/123456'
        if cr and "/" in cr and cr.rsplit("/", 1)[1].strip().isdigit():
            return int(cr.rsplit("/", 1)[1])
        n = r.headers.get("Content-Length")
        return int(n) if (n is not None and r.status == 200) else None


def head(url, retries=3, backoff=10.0, timeout=60):
    """(exists, size or None). 404 -> (False, None); retries other errors.
    If the server refuses HEAD (403/405/501), asks for byte 0 with GET instead."""
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, method="HEAD",
                                         headers={"User-Agent": psl.USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                n = r.headers.get("Content-Length")
                return True, (int(n) if n is not None else None)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False, None
            if e.code in (403, 405, 501):
                try:
                    return True, _range_size(url, timeout)
                except urllib.error.HTTPError as e2:
                    if e2.code == 404:
                        return False, None
                    last = f"HTTP {e.code}, then HTTP {e2.code} with GET Range"
                except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e2:
                    last = repr(e2)
            else:
                last = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = repr(e)
        if attempt < retries:
            time.sleep(backoff * attempt)
    raise psl.FetchError(f"HEAD failed after {retries} attempts ({last}): {url}")


def resolve(v, year):
    """First existing candidate: (relpath, size). Raises if none exists."""
    tried = []
    for rel in catalog.candidate_relpaths(v, year):
        ok, size = head(https_url(rel))
        if ok:
            return rel, size
        tried.append(rel)
    raise FileNotFoundError(f"{v.key}: none of {tried} exists at PSL")


# ----------------------------------------------------------------------------
# checks
# ----------------------------------------------------------------------------
def data_var(ds, expected):
    """The data variable: `expected` if present, else the only 3-D/4-D variable."""
    if expected in ds.variables:
        return expected
    cands = [n for n, x in ds.variables.items() if x.ndim >= 3 and n not in ("time_bnds",)]
    if len(cands) == 1:
        return cands[0]
    raise KeyError(f"variable {expected!r} not found (have {list(ds.variables)})")


def check_year_axis(ds, year):
    """Raise unless the file holds the whole year, 3-hourly, 00..21 UTC."""
    tname = "time" if "time" in ds.variables else "valid_time"
    tv = ds.variables[tname]
    t = to_datetime64(tv[:], tv.units)
    n_want = sum(hours_in_month(year, m) for m in range(1, 13)) // psl.STEP_HOURS
    t0 = np.datetime64(f"{year:04d}-01-01T00:00:00", "s")
    t_last = np.datetime64(f"{year:04d}-12-31T21:00:00", "s")
    if t.size != n_want:
        raise ValueError(f"{t.size} time steps, expected {n_want}")
    if t[0] != t0 or t[-1] != t_last:
        raise ValueError(f"time axis {t[0]} .. {t[-1]}, expected {t0} .. {t_last}")
    if not np.all(np.diff(t.astype("int64")) == 3 * 3600):
        raise ValueError("time step not 3 h everywhere")


def edges_on_grid(lat, lon, box=BIGEU):
    lon180 = ((np.asarray(lon) + 180.0) % 360.0) - 180.0
    def has(a, x):
        return np.any(np.abs(np.asarray(a, float) - x) < EPS)
    return (has(lat, box.north) and has(lat, box.south)
            and has(lon180, box.west) and has(lon180, box.east))


def check_month(res, v, year, month, src_lat, src_lon, log, tag):
    """Raise on structural problems; warn on missing values. Returns n_missing."""
    d = res["data"]
    lat, lon = res["lat"], res["lon"]
    if not (np.all(np.diff(lat) < 0) and lat.max() <= BIGEU.north + EPS and lat.min() >= BIGEU.south - EPS):
        raise ValueError(f"{tag}: latitudes {lat[0]}..{lat[-1]} not north->south inside the box")
    if not (np.all(np.diff(lon) > 0) and lon.min() >= BIGEU.west - EPS and lon.max() <= BIGEU.east + EPS):
        raise ValueError(f"{tag}: longitudes {lon[0]}..{lon[-1]} not increasing inside the box")
    if edges_on_grid(src_lat, src_lon):
        if not (np.isclose(lat[0], BIGEU.north) and np.isclose(lat[-1], BIGEU.south)
                and np.isclose(lon[0], BIGEU.west) and np.isclose(lon[-1], BIGEU.east)):
            raise ValueError(f"{tag}: box edges missing ({lat[0]}..{lat[-1]}, {lon[0]}..{lon[-1]})")
    if res["times"] is not None:
        nt = hours_in_month(year, month) // psl.STEP_HOURS
        if d.shape[0] != nt:
            raise ValueError(f"{tag}: {d.shape[0]} time steps, expected {nt}")
    if v.levels is not None and not np.allclose(res["levels"], v.levels):
        raise ValueError(f"{tag}: levels {res['levels']} != {v.levels}")
    nnan = int(np.isnan(d).sum())
    if nnan and not v.land_only:
        log.warn(f"{tag}: {nnan} missing values")
    return nnan


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def global_attrs(v, rel, year):
    ga = dict(
        title=f"20CRv3 ensemble mean, {v.prefix}, bigeu box (85N-30N, 30W-65E)",
        source=https_url(rel),
        psl_file=rel,
        variable_note=v.note,
        citation=CITATION,
        grid="PSL regular 1 degree grid (interpolated by PSL from the T254 Gaussian grid), "
             "box cut without interpolation",
    )
    if v.land_only:
        ga["missing_values"] = LAND_ONLY_NOTE
    if year is not None:
        ga["stream"] = psl.stream(year)
        ga["production_stream"] = catalog.production_stream(year)
    return ga


# ----------------------------------------------------------------------------
# one variable
# ----------------------------------------------------------------------------
def process_var(v, year, args, log, workdir):
    tag = f"{v.kind_dir}/{v.key} {year if year is not None else ''}".strip()
    dpath = done_path(args.archive_root, v, year)
    if os.path.exists(dpath) and not args.force:
        log(f"[{tag}] done already, skipped")
        return "skipped"

    t_start = time.time()
    rel, size = resolve(v, year)
    url = https_url(rel)
    log(f"[{tag}] {url}  ({size / 1e6:.1f} MB)" if size else f"[{tag}] {url}")

    if size:
        free = shutil.disk_usage(workdir).free
        need = size * FREE_MARGIN + 1e9
        if free < need:
            raise OSError(f"not enough space in {workdir}: {free / 1e9:.1f} GB free, "
                          f"need {need / 1e9:.1f} GB")

    dest = os.path.join(workdir, os.path.basename(rel))
    try:
        nbytes, secs = psl.fetch(url, dest)
        rate = nbytes / 1e6 / secs if secs > 0 else float("nan")
        log(f"    downloaded {nbytes / 1e6:.1f} MB in {secs:.1f} s ({rate:.1f} MB/s)")
        if size and nbytes != size:
            raise IOError(f"downloaded {nbytes} bytes, server said {size}")

        months_info = {}
        with netCDF4.Dataset(dest) as ds:
            var = data_var(ds, v.ncvar)
            long_name = str(getattr(ds.variables[var], "long_name", ""))
            hint = catalog.kind_hint(long_name)
            if hint is not None and hint != v.kind:
                log.warn(f"{tag}: catalog kind {v.kind!r} but long_name says {hint!r} ({long_name})")
            latname = "lat" if "lat" in ds.variables else "latitude"
            lonname = "lon" if "lon" in ds.variables else "longitude"
            src_lat = ds.variables[latname][:]
            src_lon = ds.variables[lonname][:]
            ga = global_attrs(v, rel, year)
            label = psl.INTERVAL_LABEL if v.kind != "inst" else None

            if v.kind_dir == "const":
                res = read_box(ds, var)
                if res["times"] is not None:          # constant stored with 1 time step
                    res = dict(res, data=res["data"][0], times=None)
                nnan = check_month(res, v, None, None, src_lat, src_lon, log, tag)
                out = const_path(args.archive_root, v)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                write_box(out, res, v.key, "inst", global_attrs=ga)
                months_info["const"] = dict(file=out, shape=list(res["data"].shape), missing=nnan)
            else:
                check_year_axis(ds, year)
                for m in range(1, 13):
                    t0, t1 = month_bounds(year, m)
                    res = read_box(ds, var, t0, t1, levels=v.levels)
                    mtag = f"{tag}-{m:02d}"
                    nnan = check_month(res, v, year, m, src_lat, src_lon, log, mtag)
                    out = month_path(args.archive_root, v, year, m)
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    write_box(out, res, v.key, v.kind, label=label, global_attrs=ga)
                    months_info[f"{year:04d}{m:02d}"] = dict(
                        shape=list(res["data"].shape), missing=nnan,
                        bytes=os.path.getsize(out))
        write_json(dpath, dict(
            key=v.key, prefix=v.prefix, kind=v.kind, year=year, psl_file=rel, url=url,
            bytes=nbytes, download_seconds=round(secs, 1),
            total_seconds=round(time.time() - t_start, 1), long_name=long_name,
            months=months_info, gradpop=__version__,
            written=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))
        nmiss = sum(x["missing"] for x in months_info.values())
        if v.land_only and nmiss:
            per = [x["missing"] for x in months_info.values()]
            log(f"    missing values over open sea (expected, land/sea-ice only): "
                f"{min(per)}..{max(per)} per month")
        log(f"    wrote {len(months_info)} file(s), missing values {nmiss}, "
            f"{time.time() - t_start:.0f} s in total -> {dpath}")
        return "done"
    finally:
        if os.path.exists(dest) and not args.keep_download:
            os.remove(dest)


# ----------------------------------------------------------------------------
# dry run: names, sizes, metadata (no download)
# ----------------------------------------------------------------------------
def dry_run_var(v, year, log):
    tag = f"{v.kind_dir}/{v.key}"
    rel, size = resolve(v, year)
    msg = f"[{tag}] {rel}  {size / 1e6:8.1f} MB" if size else f"[{tag}] {rel}  size ?"
    with netCDF4.Dataset(opendap_url(rel)) as ds:
        var = data_var(ds, v.ncvar)
        x = ds.variables[var]
        long_name = str(getattr(x, "long_name", ""))
        units = str(getattr(x, "units", ""))
        hint = catalog.kind_hint(long_name)
        msg += f"  var={var} dims={x.dimensions} shape={x.shape} units={units!r}"
        log(msg)
        log(f"      long_name={long_name!r}  catalog kind={v.kind}"
            + (f"  long_name suggests {hint}" if hint else ""))
        if hint is not None and hint != v.kind:
            log.warn(f"{tag}: catalog kind {v.kind!r} but long_name suggests {hint!r}")
        if var != v.ncvar:
            log.warn(f"{tag}: variable is {var!r}, catalog says {v.ncvar!r}")
        if v.levels is not None:
            lname = [d for d in x.dimensions if d not in ("time", "lat", "lon")][0]
            lev = np.asarray(ds.variables[lname][:], float)
            missing = [L for L in v.levels if not np.any(np.isclose(lev, L))]
            if missing:
                log.fail(f"{tag}: levels {missing} not in file ({lev.tolist()})")
    return size or 0


# ----------------------------------------------------------------------------
def select_vars(kinds, keys):
    out = []
    for k in kinds:
        out += catalog.KINDS[k]
    if keys:
        unknown = set(keys) - set(catalog.BY_KEY)
        if unknown:
            raise SystemExit(f"unknown variable(s): {sorted(unknown)}")
        out = [v for v in out if v.key in keys]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--year", type=int)
    g.add_argument("--task", type=int, help="SGE task id (1 = 1940 ... 76 = 2015, 77 = 1939 ... 180 = 1836)")
    ap.add_argument("--print-year", action="store_true", help="print the year of --task and exit")
    ap.add_argument("--kinds", nargs="+", default=["sfc", "plev"], choices=["const", "sfc", "plev"])
    ap.add_argument("--vars", nargs="+", help="only these variable keys (see catalog.py)")
    ap.add_argument("--dry-run", action="store_true", help="check names, sizes and metadata; no download")
    ap.add_argument("--force", action="store_true", help="redo variables that are already done")
    ap.add_argument("--keep-download", action="store_true", help="keep the yearly PSL files in scratch")
    ap.add_argument("--archive-root", default=DEFAULT_ARCHIVE)
    ap.add_argument("--scratch", default=paths.scratch("20crv3_dl"))
    ap.add_argument("--no-log-file", action="store_true",
                    help="log to stdout only (the SGE script redirects stdout itself)")
    args = ap.parse_args(argv)

    year = args.year if args.year is not None else catalog.year_for_task(args.task)
    if args.print_year:
        print(year)
        return 0
    for p in (args.archive_root, args.scratch):
        if paths.is_tmp(p):
            print(f"refusing {p}: never write to /tmp (use Lustre)", file=sys.stderr)
            return 2

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    logfile = None if args.no_log_file else os.path.join(
        args.archive_root, "log", f"{year:04d}",
        f"{'dryrun' if args.dry_run else 'download'}_{year:04d}_{stamp}.log")
    log = Log(logfile)
    try:
        return _run(args, year, log, logfile)
    finally:
        log.close()


def _run(args, year, log, logfile):
    vars_ = select_vars(args.kinds, args.vars)
    log(f"gradpop {__version__} 20CRv3 download  year={year} stream={psl.stream(year)} "
        f"production_stream={catalog.production_stream(year)}  "
        f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  host={os.uname().nodename}")
    log(f"archive={args.archive_root}  scratch={args.scratch}  variables={len(vars_)}"
        + ("  DRY RUN" if args.dry_run else ""))
    if logfile:
        log(f"log={logfile}")

    counts = {"done": 0, "skipped": 0, "failed": 0}
    if args.dry_run:
        total = 0
        for v in vars_:
            try:
                total += dry_run_var(v, year, log)
            except Exception as e:
                log.fail(f"{v.kind_dir}/{v.key}: {e}")
        log(f"\ntotal size of the {len(vars_)} PSL files for {year}: {total / 1e9:.1f} GB")
    else:
        job = os.environ.get("JOB_ID", "local")
        task = os.environ.get("SGE_TASK_ID", str(os.getpid()))
        workdir = os.path.join(args.scratch, f"{job}.{task}")
        os.makedirs(workdir, exist_ok=True)
        try:
            for v in vars_:
                y = None if v.kind_dir == "const" else year
                try:
                    counts[process_var(v, y, args, log, workdir)] += 1
                except Exception as e:
                    counts["failed"] += 1
                    log.fail(f"{v.kind_dir}/{v.key} {y or ''}: {e}")
                    log(traceback.format_exc(limit=4))
        finally:
            try:
                os.rmdir(workdir)
            except OSError:
                pass
        log(f"\nyear {year}: done {counts['done']}, skipped {counts['skipped']}, "
            f"failed {counts['failed']}")

    if log.warns:
        log(f"{len(log.warns)} warning(s):")
        for m in log.warns:
            log(f"  - {m}")
    if log.fails:
        log(f"{len(log.fails)} problem(s):")
        for m in log.fails:
            log(f"  - {m}")
    code = 1 if log.fails else 0
    log(f"exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
