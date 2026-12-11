"""Step-0 test of 20CRv3 access from NOAA PSL for the bigeu box.

For each test month and file it tries some of
    opendap OPeNDAP hyperslabs (two longitude pieces; one read per level)  [main]
    ncss2   NetCDF Subset Service, two requests (330..359.999 and 0..65)  [fallback]
    ncss1   NetCDF Subset Service, one request with west=-30, east=65    (slow)
    https   whole yearly file (only for the first file and month)
then checks grid, time axis and missing values, compares the methods,
writes one archive-format file per variable, tests the routes for a spread
file, and checks the time labelling of apcp and dswrf against ERA5 tp/ssrd.
Interval fields are expected END-labelled (psl.INTERVAL_LABEL).

All output (raw downloads, archive-format files, summary.json and the log)
goes to --outdir on Lustre; /tmp is refused.

Usage (PPI login node, in the repo folder):
    source ~/etc/profile_rhel8_python.sh
    python3 -m gradpop.c20crv3.test_access
The log is written to <outdir>/test_access_<YYYYmmdd_HHMM>.log as well.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import traceback

import numpy as np
import netCDF4

from gradpop import labelcheck, paths
from gradpop.domain import BIGEU, expected_shape, ncss_boxes
from gradpop.ncio import read_box, write_box
from gradpop.timeaxis import hours_in_month, month_bounds, to_datetime64
from gradpop.c20crv3 import psl

ERA5_ROOT = "/lustre/storeB/project/metkl/senorge2/archive/era5/original_bigeu/nc/sfc"
DEFAULT_OUTDIR = paths.scratch("gradpop_test")
DEFAULT_MONTHS = ["1950-01", "1990-07"]
DEFAULT_FILES = ["apcp", "dswrf", "t2m", "air_prs"]
ALL_METHODS = ["opendap", "ncss2", "ncss1", "https"]
DEFAULT_METHODS = ["opendap", "ncss2"]
DEFAULT_SPREAD_METHODS = ["opendap", "ncss2", "https"]
NORWAY = dict(north=71.0, south=58.0, west=5.0, east=31.0)
STEP_H = psl.STEP_HOURS

FAILS = []
WARNS = []
_LOG = None


def log(msg=""):
    print(msg, flush=True)
    if _LOG is not None:
        _LOG.write(msg + "\n")
        _LOG.flush()


def fail(msg):
    FAILS.append(msg)
    log(f"  FAILED: {msg}")


def warn(msg):
    WARNS.append(msg)
    log(f"  WARNING: {msg}")


def mb(n):
    return f"{n / 1e6:.1f} MB"


# ----------------------------------------------------------------------------
# one method
# ----------------------------------------------------------------------------
def levels_for(key):
    return psl.PLEV if psl.FILES[key][0] == "prs" else None


def get_ncss(key, year, t0, t1, rawdir, pieces, accept, keep_raw, spread=False):
    """Download via NCSS (1 or 2 boxes), then cut the exact box locally."""
    t_last = t1 - np.timedelta64(STEP_H * 3600, "s")
    if pieces == 1:
        boxes = [dict(north=BIGEU.north, south=BIGEU.south, west=BIGEU.west, east=BIGEU.east)]
    else:
        boxes = ncss_boxes(BIGEU, source_lon_0_360=True)
    nbytes, secs, results = 0, 0.0, []
    tag = "spread_" if spread else ""
    for i, bb in enumerate(boxes):
        url = psl.ncss_url(key, year, bb, t0, t_last, accept=accept, spread=spread)
        dest = os.path.join(rawdir, f"{tag}{key}_{year}_ncss{pieces}_{i}.nc")
        log(f"    GET {url}")
        try:
            n, s = psl.fetch(url, dest)
            nbytes += n
            secs += s
            with netCDF4.Dataset(dest) as ds:
                res = read_box(ds, psl.varname(key), t0, t1, levels=levels_for(key))
        finally:
            if not keep_raw and os.path.exists(dest):
                os.remove(dest)
        results.append(res)
    if len(results) == 1:
        res = results[0]
    else:
        res = dict(results[0])
        lon = np.concatenate([r["lon"] for r in results])
        # unique() sorts and drops columns returned by both requests (edges)
        _, first = np.unique(np.round(lon, 6), return_index=True)
        res["lon"] = lon[first]
        res["data"] = np.concatenate([r["data"] for r in results], axis=-1)[..., first]
        res["n_reads"] = sum(r["n_reads"] for r in results)
    return res, nbytes, secs, len(boxes)


def get_opendap(key, year, t0, t1, spread=False):
    url = psl.opendap_url(key, year, spread=spread)
    log(f"    OPeNDAP {url}")
    s0 = time.time()
    with netCDF4.Dataset(url) as ds:
        res = read_box(ds, psl.varname(key), t0, t1, levels=levels_for(key))
    secs = time.time() - s0
    return res, res["data"].nbytes, secs, res["n_reads"]


def get_https(key, year, t0, t1, rawdir, keep, spread=False):
    url = psl.https_url(key, year, spread=spread)
    dest = os.path.join(rawdir, ("spread_" if spread else "") + os.path.basename(url))
    log(f"    GET {url}")
    try:
        n, s = psl.fetch(url, dest)
        with netCDF4.Dataset(dest) as ds:
            res = read_box(ds, psl.varname(key), t0, t1, levels=levels_for(key))
    finally:
        if not keep and os.path.exists(dest):
            os.remove(dest)
    return res, n, s, 1


def run_method(m, key, year, t0, t1, rawdir, args, spread=False):
    if m == "opendap":
        return get_opendap(key, year, t0, t1, spread=spread)
    if m == "ncss2":
        return get_ncss(key, year, t0, t1, rawdir, 2, args.accept, args.keep_raw, spread=spread)
    if m == "ncss1":
        return get_ncss(key, year, t0, t1, rawdir, 1, args.accept, args.keep_raw, spread=spread)
    if m == "https":
        return get_https(key, year, t0, t1, rawdir, args.keep_raw, spread=spread)
    raise ValueError(m)


# ----------------------------------------------------------------------------
# checks
# ----------------------------------------------------------------------------
def check(res, key, year, month, tag):
    nt = hours_in_month(year, month) // STEP_H
    nlat, nlon = expected_shape(BIGEU, 1.0, 1.0)
    want = (nt,) + ((len(psl.PLEV),) if levels_for(key) else ()) + (nlat, nlon)
    d = res["data"]
    ok = True
    if d.shape != want:
        fail(f"{tag}: shape {d.shape} != {want}")
        ok = False
    lat, lon = res["lat"], res["lon"]
    if not (np.isclose(lat[0], 85) and np.isclose(lat[-1], 30) and np.all(np.diff(lat) < 0)):
        fail(f"{tag}: latitude {lat[0]}..{lat[-1]} not 85 -> 30 decreasing")
        ok = False
    if not (np.isclose(lon[0], -30) and np.isclose(lon[-1], 65) and np.allclose(np.diff(lon), 1.0)):
        fail(f"{tag}: longitude {lon[0]}..{lon[-1]} not -30 .. 65 step 1")
        ok = False
    t = res["times"]
    t0, _ = month_bounds(year, month)
    if t.size and (t[0] != t0 or not np.all(np.diff(t.astype("int64")) == STEP_H * 3600)):
        fail(f"{tag}: time axis starts {t[0]} or step not {STEP_H} h")
        ok = False
    if levels_for(key) is not None and not np.allclose(res["levels"], psl.PLEV):
        fail(f"{tag}: levels {res['levels']}")
        ok = False
    nnan = int(np.isnan(d).sum())
    if nnan:
        fail(f"{tag}: {nnan} missing values")
        ok = False
    return ok, nnan


def compare(results, key, ym):
    """Max abs difference of every method against the first successful one."""
    names = [m for m in results if results[m] is not None]
    if len(names) < 2:
        return
    ref = names[0]
    for m in names[1:]:
        a, b = results[ref]["data"], results[m]["data"]
        if a.shape != b.shape:
            fail(f"[{ym}] {key}: {m} shape {b.shape} differs from {ref} {a.shape}")
            continue
        both = np.isfinite(a) & np.isfinite(b)
        if not both.any():
            fail(f"[{ym}] {key}: {m} vs {ref}: no common finite values")
            continue
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            fail(f"[{ym}] {key}: {m} and {ref} differ in missing values")
        diff = float(np.abs(a - b)[both].max())
        log(f"    max |{m} - {ref}| = {diff:.3g}")
        if diff > 1e-3 * max(1.0, float(np.abs(a[both]).max())):
            fail(f"[{ym}] {key}: {m} differs from {ref} by {diff}")


def result_line(m, ok, res, nbytes, secs, nreq, nnan):
    log(f"    {m:8s} {'OK ' if ok else 'BAD'} shape={res['data'].shape} "
        f"{mb(nbytes)} {secs:6.1f} s  requests/reads={nreq}  missing={nnan}  "
        f"outside_valid_range={res.get('n_out_of_range', 0)}  "
        f"(file says coordinate_defines={res['time_attrs'].get('coordinate_defines', '-')})")


# ----------------------------------------------------------------------------
# label check against ERA5
# ----------------------------------------------------------------------------
def era5_path(root, var, year, month):
    return os.path.join(root, var, f"{year:04d}", f"era5_sfc_{var}_{year:04d}{month:02d}.nc")


def read_era5(path):
    with netCDF4.Dataset(path) as ds:
        var = [v for v in ds.variables if ds.variables[v].ndim == 3][0]
        tname = "valid_time" if "valid_time" in ds.variables else "time"
        tv = ds.variables[tname]
        times = to_datetime64(tv[:], tv.units)
        lat = np.asarray(ds.variables["latitude"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["longitude"][:], dtype=np.float64)
        vals = np.ma.filled(ds.variables[var][:].astype(np.float32), np.nan)
    return vals, times, lat, lon


def label_check(res, era5_file, name, expected, step=STEP_H):
    log(f"  label check: 20CRv3 {name} vs {os.path.basename(era5_file)} (expected: {expected}-labelled)")
    if not os.path.exists(era5_file):
        log(f"    ERA5 file not found, skipped: {era5_file}")
        return None
    vals, times, elat, elon = read_era5(era5_file)
    sums, ends = labelcheck.hourly_to_3h_end(vals, times, step)
    del vals
    ref = labelcheck.coarsen(sums.astype(np.float32), elat, elon, res["lat"], res["lon"])
    del sums
    mask = labelcheck.interior_mask(res["lat"], res["lon"], elat, elon)
    rows = labelcheck.lag_table(res["data"], res["times"], ref, ends, step, mask=mask)
    log("    lag(h)   n    r_anom   r_domainmean   (lag 0 = start-labelled, -3 = end-labelled)")
    for r in rows:
        log(f"    {r['lag']:+4d}  {r['n']:4d}   {r['r_anom']:7.3f}   {r['r_mean']:7.3f}")
    v = labelcheck.verdict(rows, step)
    log(f"    verdict: {v}-labelled" if v != "unclear" else "    verdict: unclear")
    if v == "unclear":
        warn(f"label check {name}: unclear (expected {expected})")
    elif v != expected:
        fail(f"label check {name}: {v}-labelled, expected {expected}")

    # mean over Norway, by UTC hour (20CRv3: by label; ERA5: period end)
    la, lo = res["lat"], res["lon"]
    sel = ((la[:, None] <= NORWAY["north"]) & (la[:, None] >= NORWAY["south"])
           & (lo[None, :] >= NORWAY["west"]) & (lo[None, :] <= NORWAY["east"]))
    hrs = (res["times"].astype("int64") // 3600) % 24
    ehrs = (ends.astype("int64") // 3600) % 24
    log("    mean over Norway box (58-71N, 5-31E) by UTC hour of the 20CRv3 label h:")
    log("      label h   20CRv3     | ERA5 period ending h | ERA5 period ending h+3")
    log("                           |  (if end-labelled)   |  (if start-labelled)")

    def emean(hour):
        m = ehrs == hour % 24
        return np.nanmean(ref[m][:, sel]) if np.any(m) else np.nan

    for h in range(0, 24, step):
        a = np.nanmean(res["data"][hrs == h][:, sel]) if np.any(hrs == h) else np.nan
        log(f"      {h:02d} UTC  {a:11.4g}   |   {emean(h):12.4g}       |   {emean(h + step):12.4g}")
    return dict(rows=rows, verdict=v)


def _clean_rows(rows):
    return [{k: (None if isinstance(v, float) and not np.isfinite(v) else v)
             for k, v in r.items()} for r in rows]


# ----------------------------------------------------------------------------
def main(argv=None):
    global _LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", nargs="+", default=DEFAULT_MONTHS, help="YYYY-MM")
    ap.add_argument("--files", nargs="+", default=DEFAULT_FILES, choices=sorted(psl.FILES))
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=ALL_METHODS)
    ap.add_argument("--accept", default="netcdf4-classic", help="NCSS output format")
    ap.add_argument("--spread-file", default="apcp", help="file key for the spread test ('' = skip)")
    ap.add_argument("--spread-methods", nargs="+", default=DEFAULT_SPREAD_METHODS, choices=ALL_METHODS)
    ap.add_argument("--era5-root", default=ERA5_ROOT)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR,
                    help=f"output folder on Lustre (default {DEFAULT_OUTDIR}); /tmp is refused")
    ap.add_argument("--keep-raw", action="store_true",
                    help="keep NCSS / HTTPS downloads in <outdir>/raw (default: delete after reading)")
    args = ap.parse_args(argv)

    if paths.is_tmp(args.outdir):
        print(f"refusing --outdir {args.outdir}: never write to /tmp (use Lustre)", file=sys.stderr)
        return 2
    rawdir = os.path.join(args.outdir, "raw")
    ncdir = os.path.join(args.outdir, "nc")
    os.makedirs(rawdir, exist_ok=True)
    os.makedirs(ncdir, exist_ok=True)
    logpath = os.path.join(args.outdir, f"test_access_{dt.datetime.now():%Y%m%d_%H%M}.log")
    _LOG = open(logpath, "w")
    FAILS.clear()
    WARNS.clear()
    try:
        return _run(args, rawdir, ncdir, logpath)
    finally:
        _LOG.close()
        _LOG = None


def _run(args, rawdir, ncdir, logpath):
    log(f"gradpop test_access  {dt.datetime.now():%Y-%m-%d %H:%M}  outdir={args.outdir}")
    log(f"methods={' '.join(args.methods)}  spread methods={' '.join(args.spread_methods)}  "
        f"expected interval label={psl.INTERVAL_LABEL}")
    summary = []
    https_done = False

    for ym in args.months:
        year, month = (int(x) for x in ym.split("-"))
        t0, t1 = month_bounds(year, month)
        log(f"\n=== {ym}  stream {psl.stream(year)} ===")
        apcp_res = dswrf_res = None
        for key in args.files:
            log(f"\n[{ym}] {key}  ({psl.relpath(key, year)}, kind={psl.kind(key)})")
            results = {}
            for m in args.methods:
                if m == "https" and https_done:
                    continue
                try:
                    res, nbytes, secs, nreq = run_method(m, key, year, t0, t1, rawdir, args)
                    if m == "https":
                        https_done = True
                except Exception as e:
                    fail(f"[{ym}] {key} {m}: {e}")
                    log(traceback.format_exc(limit=3))
                    results[m] = None
                    summary.append(dict(month=ym, file=key, method=m, ok=False, error=str(e)))
                    continue
                ok, nnan = check(res, key, year, month, f"[{ym}] {key} {m}")
                result_line(m, ok, res, nbytes, secs, nreq, nnan)
                results[m] = res
                summary.append(dict(month=ym, file=key, method=m, ok=ok, bytes=nbytes,
                                    seconds=round(secs, 1), requests=nreq, missing=nnan,
                                    outside_valid_range=res.get("n_out_of_range", 0),
                                    shape=list(res["data"].shape)))
            compare(results, key, ym)

            good = next((r for r in results.values() if r is not None), None)
            if good is not None:
                out = os.path.join(ncdir, f"20crv3_{key}_{year:04d}{month:02d}.nc")
                try:
                    write_box(out, good, psl.varname(key), psl.kind(key), label=psl.label(key),
                              global_attrs=dict(source=psl.opendap_url(key, year),
                                                stream=psl.stream(year),
                                                note="gradpop step-0 test file"))
                    log(f"    wrote {out} ({mb(os.path.getsize(out))})")
                except Exception as e:
                    fail(f"[{ym}] {key}: writing {out}: {e}")
                if key == "apcp":
                    apcp_res = good
                if key == "dswrf":
                    dswrf_res = good

        if args.spread_file:
            key = args.spread_file
            log(f"\n[{ym}] spread {key}  ({psl.relpath(key, year, spread=True)})")
            results = {}
            for m in args.spread_methods:
                try:
                    res, nbytes, secs, nreq = run_method(m, key, year, t0, t1, rawdir, args, spread=True)
                except Exception as e:
                    fail(f"[{ym}] spread {key} {m}: {e}")
                    results[m] = None
                    summary.append(dict(month=ym, file=f"spread_{key}", method=m, ok=False, error=str(e)))
                    continue
                ok, nnan = check(res, key, year, month, f"[{ym}] spread {key} {m}")
                result_line(m, ok, res, nbytes, secs, nreq, nnan)
                log(f"             min/max={np.nanmin(res['data']):.3g}/{np.nanmax(res['data']):.3g}")
                results[m] = res
                summary.append(dict(month=ym, file=f"spread_{key}", method=m, ok=ok, bytes=nbytes,
                                    seconds=round(secs, 1), requests=nreq, missing=nnan))
            compare(results, f"spread {key}", ym)

        log("")
        for res, var, name in ((apcp_res, "tp", "apcp"), (dswrf_res, "ssrd", "dswrf")):
            if res is None:
                continue
            try:
                lc = label_check(res, era5_path(args.era5_root, var, year, month), name,
                                 psl.INTERVAL_LABEL)
                if lc:
                    summary.append(dict(month=ym, file=name, method="labelcheck",
                                        verdict=lc["verdict"], expected=psl.INTERVAL_LABEL,
                                        rows=_clean_rows(lc["rows"])))
            except Exception as e:
                fail(f"[{ym}] label check {name}: {e}")
                log(traceback.format_exc(limit=3))

    sumpath = os.path.join(args.outdir, "summary.json")
    try:
        with open(sumpath, "w") as f:
            json.dump(summary, f, indent=1)
        log(f"\nsummary: {sumpath}")
    except Exception as e:
        fail(f"writing {sumpath}: {e}")
    log(f"log:     {logpath}")
    if WARNS:
        log(f"{len(WARNS)} warning(s):")
        for m in WARNS:
            log(f"  - {m}")
    if FAILS:
        log(f"{len(FAILS)} problem(s):")
        for m in FAILS:
            log(f"  - {m}")
    code = 1 if FAILS else 0
    log(f"exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
