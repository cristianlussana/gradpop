"""Quality check of the 20CRv3 bigeu archive (ensemble mean, 1836-2015).

Part A  `markers`  from the done markers only (seconds, no data read):
        missing values per variable-year (expected ones of land-only fields
        separated), unusual land-only missing counts, file sizes and download
        speeds. -> qc/markers.csv, qc/markers_report.txt
Part B  `part`     from the data, one SGE task per decade (sge/run_20crv3_qc.sh):
        per series (21 surface fields; 6 pressure-level fields at 850 and
        500 hPa) and region (box, Norway 58-71N 5-31E, Norway land) and month:
        mean, min, max, missing count, values outside physical limits; plus the
        mean of 1 January and 31 December of every year.
        -> qc/part/qc_part_<Y0>_<Y1>.nc
        `jumps`    maps of the New-Year step of one series (default weasd), every
                   year, with a robust z-score per grid point against the ordinary
                   New Years: where a join jump sits. -> qc/jumps_<series>.nc
        `merge`    joins the parts, computes the New-Year steps (1 Jan Y minus
        31 Dec Y-1) and flags steps at the production-stream joins (1 Jan of
        1841, 1846, ..., 2011) and the SI -> MO switch (1981) whose robust
        z-score against the ordinary New Years exceeds 4.
        -> qc/qc_20crv3_summary.nc (small; to upload), qc/qc_report.txt

Usage (PPI, repo folder, module Python):
    python3 -m gradpop.c20crv3.qc markers
    qsub sge/run_20crv3_qc.sh                 # Part B, 18 tasks (decades)
    python3 -m gradpop.c20crv3.qc merge
    python3 -m gradpop.c20crv3.qc jumps --series weasd    # interactive, a few minutes
Never writes to /tmp.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import os
import sys

import numpy as np
import netCDF4

from gradpop import __version__, paths
from gradpop.c20crv3 import catalog
from gradpop.c20crv3.download import DEFAULT_ARCHIVE, const_path, done_path, month_path
from gradpop.timeaxis import to_datetime64

QC_LEVELS = (850, 500)
FIRST, LAST = catalog.FIRST_YEAR, catalog.LAST_YEAR
DECADE_START = FIRST                      # tasks: 1836-1845, 1846-1855, ..., 2006-2015
N_DECADES = (LAST - FIRST) // 10 + 1      # 18
Z_FLAG = 4.0
STREAM_SWITCH_YEAR = 1981                 # SI (<=1980) -> MO (>=1981)

REGIONS = ("box", "norway", "norway_land")
NORWAY = dict(north=71.0, south=58.0, west=5.0, east=31.0)
LAND_FRACTION = 0.5

# Physical limits (native units) for the out-of-range count; generous on purpose.
LIMITS = {
    "air2m": (170, 340), "tmax2m": (170, 340), "tmin2m": (170, 340), "skt": (170, 350),
    "shum2m": (0, 0.05), "uwnd10m": (-80, 80), "vwnd10m": (-80, 80),
    "apcp": (0, 300), "weasd": (0, 1e6), "snod": (0, 100),
    "dswrf": (0, 1400), "dlwrf": (30, 700), "lhtfl": (-500, 1500), "shtfl": (-1000, 1500),
    "prmsl": (87000, 110000), "pres": (45000, 110000),
    "tcdc": (0, 100.5),                   # PSL packing gives up to 100.5 %
    "pr_wtr": (0, 120), "snowc": (0, 100), "hpbl": (0, 8000), "icec": (0, 1),
    "air": (170, 330), "hgt": (-1000, 13000), "shum": (0, 0.05),
    "uwnd": (-150, 150), "vwnd": (-150, 150), "omega": (-20, 20),
}


# ----------------------------------------------------------------------------
# series, years, regions
# ----------------------------------------------------------------------------
def series_list():
    """[(name, Var, level or None)]: 21 surface fields + 6 x 2 pressure levels."""
    out = [(v.key, v, None) for v in catalog.SFC]
    for v in catalog.PLEVV:
        for L in QC_LEVELS:
            out.append((f"{v.key}_{L}", v, L))
    return out


def series_key(name: str) -> str:
    """Catalog key of a series name: 'air_850' -> 'air', 'pr_wtr' -> 'pr_wtr'."""
    head, _, tail = name.rpartition("_")
    return head if tail.isdigit() and head else name


def decade_years(task: int):
    if not 1 <= task <= N_DECADES:
        raise ValueError(f"task {task} outside 1..{N_DECADES}")
    y0 = DECADE_START + 10 * (task - 1)
    return y0, min(y0 + 9, LAST)


def is_join(year: int) -> bool:
    """1 Jan of a production-stream join (1841, 1846, ..., 2011)."""
    return year > FIRST and (year - FIRST) % catalog.STREAM_BLOCK_YEARS == 0


def region_masks(lat, lon, land=None):
    lat = np.asarray(lat)[:, None]
    lon = np.asarray(lon)[None, :]
    box = np.ones((lat.shape[0], lon.shape[1]), bool)
    nor = ((lat >= NORWAY["south"]) & (lat <= NORWAY["north"])
           & (lon >= NORWAY["west"]) & (lon <= NORWAY["east"]))
    if land is None:
        nland = np.zeros_like(box)
    else:
        nland = nor & (np.asarray(land) >= LAND_FRACTION)
    return {"box": box, "norway": nor, "norway_land": nland}


def read_land(root):
    p = const_path(root, catalog.BY_KEY["land"])
    if not os.path.exists(p):
        return None
    with netCDF4.Dataset(p) as ds:
        return np.ma.filled(ds["land"][:].astype(np.float32), np.nan)


def robust_z(x, ref):
    """(x - median(ref)) / (1.4826 MAD(ref)); inf where MAD is 0 and x differs."""
    ref = np.asarray(ref, float)
    ref = ref[np.isfinite(ref)]
    x = np.asarray(x, float)
    if ref.size < 3:
        return np.full(x.shape, np.nan)
    med = np.median(ref)
    scale = 1.4826 * np.median(np.abs(ref - med))
    with np.errstate(divide="ignore", invalid="ignore"):
        if scale > 0:
            return (x - med) / scale
        return np.where(np.isclose(x, med), 0.0, np.inf * np.sign(x - med))


def neighbour_z(x, half=5):
    """Robust z of each value against its neighbours: residual from a robust
    straight line (Theil-Sen) through the values within +-`half` positions
    (itself excluded; the window keeps 2*half neighbours at the ends), scaled
    by the robust SD of all residuals. A slow trend gives small residuals and a
    single odd year stands out. Constant series give 0."""
    x = np.asarray(x, float)
    n = x.size
    pos = np.arange(n, dtype=float)
    res = np.full(n, np.nan)
    for i in range(n):
        lo = min(max(0, i - half), max(0, n - 1 - 2 * half))
        idx = [k for k in range(lo, min(n, lo + 2 * half + 1)) if k != i and np.isfinite(x[k])]
        if len(idx) < 2:
            continue
        px, py = pos[idx], x[idx]
        dx = px[:, None] - px[None, :]
        dy = py[:, None] - py[None, :]
        up = np.triu(np.ones_like(dx, bool), 1)
        slope = np.median(dy[up] / dx[up])
        icpt = np.median(py - slope * px)
        res[i] = x[i] - (icpt + slope * pos[i])
    return robust_z(res, res)


# ----------------------------------------------------------------------------
# Part A: done markers
# ----------------------------------------------------------------------------
def markers_main(args):
    root = args.archive_root
    rows = []
    for v in catalog.SFC + catalog.PLEVV:
        for y in range(FIRST, LAST + 1):
            p = done_path(root, v, y)
            if not os.path.exists(p):
                rows.append(dict(kind=v.kind_dir, key=v.key, year=y, done=0))
                continue
            m = json.load(open(p))
            months = m.get("months", {})
            miss = [x.get("missing", 0) for x in months.values()]
            steps = sum(int((x.get("shape") or [0])[0]) for x in months.values())
            secs = m.get("download_seconds") or float("nan")
            rows.append(dict(
                kind=v.kind_dir, key=v.key, year=y, done=1, land_only=int(v.land_only),
                bytes=m.get("bytes", 0), download_s=secs,
                mb_per_s=round(m.get("bytes", 0) / 1e6 / secs, 2) if secs and secs > 0 else float("nan"),
                total_s=m.get("total_seconds", float("nan")), n_months=len(months),
                missing_total=sum(miss), missing_min=min(miss) if miss else 0,
                missing_max=max(miss) if miss else 0, n_steps=steps,
                missing_per_step=round(sum(miss) / steps, 1) if steps else float("nan")))
    os.makedirs(os.path.join(root, "qc"), exist_ok=True)
    out_csv = os.path.join(root, "qc", "markers.csv")
    cols = ["kind", "key", "year", "done", "land_only", "bytes", "download_s", "mb_per_s",
            "total_s", "n_months", "n_steps", "missing_total", "missing_min", "missing_max",
            "missing_per_step"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})

    lines = [f"gradpop {__version__} 20CRv3 QC part A (done markers)  "
             f"{dt.datetime.now():%Y-%m-%d %H:%M}", f"archive: {root}", ""]
    done = [r for r in rows if r["done"]]
    notdone = [r for r in rows if not r["done"]]
    lines.append(f"variable-years done: {len(done)} / {len(rows)}")
    for r in notdone:
        lines.append(f"  NOT DONE: {r['kind']}/{r['key']} {r['year']}")
    bad_months = [r for r in done if r["n_months"] != 12]
    for r in bad_months:
        lines.append(f"  months != 12: {r['kind']}/{r['key']} {r['year']} ({r['n_months']})")

    lines.append("\nunexpected missing values (fields that are not land-only):")
    unexp = [r for r in done if not r["land_only"] and r["missing_total"] > 0]
    lines += [f"  {r['kind']}/{r['key']} {r['year']}: {r['missing_total']}" for r in unexp] or ["  none"]

    lines.append("\nland-only fields: missing values per time step (expected over open water)\n"
                 "  (a year is unusual if far from its +-5 neighbouring years; slow trends are expected)")
    for v in catalog.SFC:
        if not v.land_only:
            continue
        rs = [r for r in done if r["key"] == v.key]
        if not rs:
            lines.append(f"  {v.key}: no years done")
            continue
        per = np.array([r["missing_per_step"] for r in rs], float)
        yrs = np.array([r["year"] for r in rs])
        lines.append(f"  {v.key}: median {np.nanmedian(per):.0f} per step, range "
                     f"{np.nanmin(per):.0f}..{np.nanmax(per):.0f}")
        dec = [f"{d}s {np.nanmean(per[(yrs >= d) & (yrs < d + 10)]):.0f}"
               for d in range(10 * (FIRST // 10), LAST + 1, 10) if ((yrs >= d) & (yrs < d + 10)).any()]
        lines.append("    by decade: " + ", ".join(dec))
        for r, zz, pp in zip(rs, neighbour_z(per), per):
            if abs(zz) > Z_FLAG:                 # nan -> False, inf -> True
                lines.append(f"    unusual: {r['year']} {pp:.0f} per step (z={zz:.1f})")

    lines.append("\nfile sizes (robust z > 4 against the +-5 neighbouring years of the variable):")
    nsize = 0
    for v in catalog.SFC + catalog.PLEVV:
        rs = [r for r in done if r["key"] == v.key and r["kind"] == v.kind_dir]
        b = np.array([r["bytes"] for r in rs], float)
        for r, zz in zip(rs, neighbour_z(b)):
            if abs(zz) > Z_FLAG:
                nsize += 1
                lines.append(f"  {r['kind']}/{r['key']} {r['year']}: {r['bytes'] / 1e6:.1f} MB (z={zz:.1f})")
    if nsize == 0:
        lines.append("  none")

    lines.append("\ndownload speed (MB/s): median by kind; slowest 5")
    for kind in ("sfc", "plev"):
        sp = np.array([r["mb_per_s"] for r in done if r["kind"] == kind], float)
        sp = sp[np.isfinite(sp)]
        if sp.size:
            lines.append(f"  {kind}: median {np.median(sp):.1f}, 10%..90% "
                         f"{np.percentile(sp, 10):.1f}..{np.percentile(sp, 90):.1f}")
    slow = sorted((r for r in done if np.isfinite(r["mb_per_s"])), key=lambda r: r["mb_per_s"])[:5]
    lines += [f"  {r['kind']}/{r['key']} {r['year']}: {r['mb_per_s']} MB/s" for r in slow]

    total = sum(r["bytes"] for r in done)
    lines.append(f"\ntotal downloaded: {total / 1e12:.2f} TB")
    report = os.path.join(root, "qc", "markers_report.txt")
    with open(report, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out_csv}\n         {report}")
    return 0


# ----------------------------------------------------------------------------
# Part B: one decade
# ----------------------------------------------------------------------------
def _read_month(path, var, level):
    """(times datetime64, data float32 (t, lat, lon), lat, lon) or None if missing."""
    if not os.path.exists(path):
        return None
    with netCDF4.Dataset(path) as ds:
        x = ds[var]
        if level is None:
            d = x[:]
        else:
            levs = np.asarray(ds["level"][:], float)
            hit = np.where(np.isclose(levs, level))[0]
            if hit.size != 1:
                raise ValueError(f"{path}: level {level} not found")
            d = x[:, int(hit[0])]
        d = np.ma.filled(d.astype(np.float32), np.nan)
        t = to_datetime64(ds["time"][:], ds["time"].units)
        return t, d, ds["latitude"][:], ds["longitude"][:]


def part_compute(root, years, series=None, log=print):
    """Statistics for `years`; returns a dict of arrays (see write_nc)."""
    series = series or series_list()
    land = read_land(root)
    if land is None:
        log("WARNING: land mask not found; region norway_land stays empty")
    ns, nr, ny = len(series), len(REGIONS), len(years)
    shp = (ns, nr, ny, 12)
    out = dict(
        mon_mean=np.full(shp, np.nan, np.float32), mon_min=np.full(shp, np.nan, np.float32),
        mon_max=np.full(shp, np.nan, np.float32), mon_nan=np.zeros(shp, np.int32),
        mon_n=np.zeros(shp, np.int32), mon_oor=np.zeros(shp, np.int32),
        day_first=np.full((ns, nr, ny), np.nan, np.float32),
        day_last=np.full((ns, nr, ny), np.nan, np.float32),
        file_missing=np.zeros((ns, ny, 12), np.int8),
    )
    masks = None
    for i, (name, v, level) in enumerate(series):
        lo, hi = LIMITS.get(v.key, (-np.inf, np.inf))
        for j, y in enumerate(years):
            for m in range(1, 13):
                got = _read_month(month_path(root, v, y, m), v.key, level)
                if got is None:
                    out["file_missing"][i, j, m - 1] = 1
                    continue
                t, d, lat, lon = got
                if masks is None:
                    masks = region_masks(lat, lon, land if land is not None and land.shape == (len(lat), len(lon)) else None)
                days = t.astype("datetime64[D]")
                for k, r in enumerate(REGIONS):
                    mk = masks[r]
                    if not mk.any():
                        continue
                    vals = d[:, mk]
                    fin = np.isfinite(vals)
                    out["mon_n"][i, k, j, m - 1] = vals.size
                    out["mon_nan"][i, k, j, m - 1] = int((~fin).sum())
                    if fin.any():
                        fv = vals[fin]
                        out["mon_mean"][i, k, j, m - 1] = fv.mean()
                        out["mon_min"][i, k, j, m - 1] = fv.min()
                        out["mon_max"][i, k, j, m - 1] = fv.max()
                        out["mon_oor"][i, k, j, m - 1] = int(((fv < lo) | (fv > hi)).sum())
                    for which, day in (("day_first", np.datetime64(f"{y:04d}-01-01")),
                                       ("day_last", np.datetime64(f"{y:04d}-12-31"))):
                        if (which == "day_first" and m == 1) or (which == "day_last" and m == 12):
                            sel = days == day
                            if sel.any():
                                dv = vals[sel]
                                if np.isfinite(dv).any():
                                    out[which][i, k, j] = np.nanmean(dv)
        log(f"  {name}: done ({len(years)} years)")
    return out


def write_nc(path, series_names, years, arrays, extra_attrs=None, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with netCDF4.Dataset(tmp, "w") as ds:
        ds.createDimension("series", len(series_names))
        ds.createDimension("region", len(REGIONS))
        ds.createDimension("year", len(years))
        ds.createDimension("month", 12)
        s = ds.createVariable("series", str, ("series",))
        for i, n in enumerate(series_names):
            s[i] = n
        r = ds.createVariable("region", str, ("region",))
        for i, n in enumerate(REGIONS):
            r[i] = n
        ds.createVariable("year", "i4", ("year",))[:] = years
        ds.createVariable("month", "i4", ("month",))[:] = np.arange(1, 13)
        dims4 = ("series", "region", "year", "month")
        dims3 = ("series", "region", "year")
        desc = {
            "mon_mean": "monthly mean over the region (finite values)",
            "mon_min": "monthly minimum", "mon_max": "monthly maximum",
            "mon_nan": "number of missing values (NaN)", "mon_n": "number of values",
            "mon_oor": "number of values outside the physical limits (attribute limits)",
            "day_first": "mean of all stamps on 1 January", "day_last": "mean of all stamps on 31 December",
            "file_missing": "1 = monthly file missing",
            "step": "day_first(Y) - day_last(Y-1): New-Year step",
            "z": "robust z-score of step against ordinary New Years of the same series/region",
            "flag": "1 = |z| > 4 at a stream join or the SI->MO switch",
        }
        for k, a in arrays.items():
            dims = dims4 if a.ndim == 4 else (dims3 if k != "file_missing" else ("series", "year", "month"))
            fill = np.float32(np.nan) if a.dtype.kind == "f" else None
            var = ds.createVariable(k, a.dtype, dims, zlib=True, complevel=4, fill_value=fill)
            var.long_name = desc.get(k, k)
            var[:] = a
        if extra:
            for k, (dims, a) in extra.items():
                var = ds.createVariable(k, a.dtype, dims)
                var[:] = a
        ds.limits = json.dumps({k: list(v) for k, v in LIMITS.items()})
        ds.regions = json.dumps(dict(norway=NORWAY, norway_land_fraction=LAND_FRACTION))
        ds.history = f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} gradpop {__version__} c20crv3.qc"
        for k, v in (extra_attrs or {}).items():
            ds.setncattr(k, v)
    os.replace(tmp, path)


def part_main(args):
    root = args.archive_root
    if args.task is not None:
        y0, y1 = decade_years(args.task)
    else:
        y0, y1 = args.years
    years = list(range(y0, y1 + 1))
    print(f"gradpop {__version__} 20CRv3 QC part B  years {y0}-{y1}  "
          f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  host={os.uname().nodename}", flush=True)
    series = series_list()
    arrays = part_compute(root, years, series, log=lambda s: print(s, flush=True))
    nmiss = int(arrays["file_missing"].sum())
    out = os.path.join(root, "qc", "part", f"qc_part_{y0:04d}_{y1:04d}.nc")
    write_nc(out, [s[0] for s in series], years, arrays,
             extra_attrs=dict(years=f"{y0}-{y1}"))
    print(f"written: {out}  (missing monthly files: {nmiss})")
    code = 1 if nmiss else 0
    print(f"exit code {code}")
    return code


# ----------------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------------
def merge_arrays(parts):
    """Concatenate part files along year; returns (series, years, arrays, missing_years)."""
    series = None
    blocks = []
    for p in sorted(parts):
        with netCDF4.Dataset(p) as ds:
            names = [str(x) for x in ds["series"][:]]
            if series is None:
                series = names
            elif names != series:
                raise ValueError(f"{p}: different series list")
            yrs = ds["year"][:].tolist()
            arr = {k: np.array(ds[k][:]) for k in ("mon_mean", "mon_min", "mon_max", "mon_nan",
                                                    "mon_n", "mon_oor", "day_first", "day_last",
                                                    "file_missing")}
            blocks.append((yrs, arr))
    years = list(range(FIRST, LAST + 1))
    ns, nr = len(series), len(REGIONS)
    full = dict(
        mon_mean=np.full((ns, nr, len(years), 12), np.nan, np.float32),
        mon_min=np.full((ns, nr, len(years), 12), np.nan, np.float32),
        mon_max=np.full((ns, nr, len(years), 12), np.nan, np.float32),
        mon_nan=np.zeros((ns, nr, len(years), 12), np.int32),
        mon_n=np.zeros((ns, nr, len(years), 12), np.int32),
        mon_oor=np.zeros((ns, nr, len(years), 12), np.int32),
        day_first=np.full((ns, nr, len(years)), np.nan, np.float32),
        day_last=np.full((ns, nr, len(years)), np.nan, np.float32),
        file_missing=np.ones((ns, len(years), 12), np.int8),
    )
    covered = set()
    for yrs, arr in blocks:
        idx = [years.index(y) for y in yrs]
        covered |= set(yrs)
        for k, a in arr.items():
            if k == "file_missing":
                full[k][:, idx] = a
            else:
                full[k][:, :, idx] = a
    missing_years = [y for y in years if y not in covered]
    return series, years, full, missing_years


def steps_and_flags(day_first, day_last, years):
    """step[s,r,y] = first(y) - last(y-1); z vs ordinary New Years; flag joins + 1981."""
    ns, nr, ny = day_first.shape
    step = np.full((ns, nr, ny), np.nan, np.float32)
    step[:, :, 1:] = day_first[:, :, 1:] - day_last[:, :, :-1]
    special = np.array([is_join(y) or y == STREAM_SWITCH_YEAR for y in years])
    ordinary = ~special
    ordinary[0] = False                       # no step into the first year
    z = np.full((ns, nr, ny), np.nan, np.float32)
    for s in range(ns):
        for r in range(nr):
            z[s, r] = robust_z(step[s, r], step[s, r, ordinary])
    flag = (special[None, None, :] & np.isfinite(step)
            & (np.abs(np.nan_to_num(z, nan=0.0, posinf=1e9, neginf=-1e9)) > Z_FLAG)).astype(np.int8)
    return step, z, flag, special


def merge_main(args):
    root = args.archive_root
    parts = glob.glob(os.path.join(root, "qc", "part", "qc_part_*.nc"))
    if not parts:
        print(f"no part files in {os.path.join(root, 'qc', 'part')}", file=sys.stderr)
        return 1
    series, years, full, missing_years = merge_arrays(parts)
    step, z, flag, special = steps_and_flags(full["day_first"], full["day_last"], years)
    full.update(step=step, z=z, flag=flag)
    is_join_arr = np.array([is_join(y) for y in years], np.int8)
    is_switch = np.array([y == STREAM_SWITCH_YEAR for y in years], np.int8)
    out = os.path.join(root, "qc", "qc_20crv3_summary.nc")
    write_nc(out, series, years, full,
             extra={"is_join": (("year",), is_join_arr), "is_stream_switch": (("year",), is_switch)},
             extra_attrs=dict(title="20CRv3 bigeu archive QC summary (gradpop)",
                              joins="production-stream joins on 1 Jan of 1841, 1846, ..., 2011; "
                                    "SI -> MO switch on 1 Jan 1981",
                              z_flag=Z_FLAG))

    names = series
    lines = [f"gradpop {__version__} 20CRv3 QC part B summary  {dt.datetime.now():%Y-%m-%d %H:%M}",
             f"archive: {root}", f"parts: {len(parts)}", ""]
    if missing_years:
        lines.append(f"years without a part file: {missing_years[0]}..{missing_years[-1]} "
                     f"({len(missing_years)})")
    fm = full["file_missing"].sum()
    lines.append(f"missing monthly files: {int(fm)}")
    for s, y, m in zip(*np.nonzero(full["file_missing"])):
        if years[y] not in missing_years:
            lines.append(f"  {names[s]} {years[y]}-{m + 1:02d}")

    lines.append("\nvalues outside physical limits (box, all years):")
    oor = full["mon_oor"][:, 0].sum(axis=(1, 2))
    any_oor = False
    for s, n in enumerate(oor):
        if n:
            any_oor = True
            yy = np.nonzero(full["mon_oor"][s, 0].sum(axis=1))[0]
            lines.append(f"  {names[s]}: {int(n)} values in {len(yy)} years "
                         f"({years[yy[0]]}..{years[yy[-1]]}); limits {LIMITS.get(series_key(names[s]))}")
    if not any_oor:
        lines.append("  none")

    lines.append("\nmissing values (box, all years) by series:")
    land_only = {v.key for v in catalog.SFC if v.land_only}
    for s, n in enumerate(full["mon_nan"][:, 0].sum(axis=(1, 2))):
        if n:
            tag = "expected (land-only)" if names[s] in land_only else "UNEXPECTED"
            lines.append(f"  {names[s]}: {int(n)} {tag}")

    lines.append(f"\nNew-Year steps flagged (|z| > {Z_FLAG:g} at a stream join or 1981):")
    nflag = 0
    for s, r, y in zip(*np.nonzero(flag)):
        nflag += 1
        lines.append(f"  {names[s]:12s} {REGIONS[r]:12s} {years[y]}"
                     f"{' (SI->MO)' if years[y] == STREAM_SWITCH_YEAR else ''}: "
                     f"step {step[s, r, y]:.4g}, z {z[s, r, y]:.1f}")
    if nflag == 0:
        lines.append("  none")
    joins = [y for y in years if is_join(y)]
    lines.append(f"\n({len(joins)} joins tested, 1981 included, for {len(names)} series x {len(REGIONS)} regions)")

    report = os.path.join(root, "qc", "qc_report.txt")
    with open(report, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out} ({os.path.getsize(out) / 1e6:.1f} MB)\n         {report}")
    return 0


# ----------------------------------------------------------------------------
# jumps: step maps of one series
# ----------------------------------------------------------------------------
def _day_mean(path, var, level, day):
    got = _read_month(path, var, level)
    if got is None:
        return None, None, None
    t, d, lat, lon = got
    sel = t.astype("datetime64[D]") == np.datetime64(day)
    if not sel.any():
        return None, lat, lon
    with np.errstate(invalid="ignore"):
        return np.nanmean(d[sel], axis=0), lat, lon


def series_by_name(name):
    for n, v, L in series_list():
        if n == name:
            return v, L
    raise SystemExit(f"unknown series {name!r}; one of: {', '.join(n for n, _, _ in series_list())}")


def jumps_main(args):
    root = args.archive_root
    v, level = series_by_name(args.series)
    years = list(range(max(FIRST + 1, args.first), min(LAST, args.last) + 1))
    step = None
    lat = lon = None
    nmiss = 0
    for k, y in enumerate(years):
        last, la, lo = _day_mean(month_path(root, v, y - 1, 12), v.key, level, f"{y - 1:04d}-12-31")
        first, la2, lo2 = _day_mean(month_path(root, v, y, 1), v.key, level, f"{y:04d}-01-01")
        la, lo = (la, lo) if la is not None else (la2, lo2)
        if step is None and la is not None:
            lat, lon = np.asarray(la), np.asarray(lo)
            step = np.full((len(years), lat.size, lon.size), np.nan, np.float32)
        if last is None or first is None:
            nmiss += 1
            continue
        step[k] = first - last
    if step is None:
        print(f"no files for {args.series} in {root}", file=sys.stderr)
        return 1
    join = np.array([is_join(y) for y in years])
    special = join | (np.array(years) == STREAM_SWITCH_YEAR)
    ref = step[~special]
    with np.errstate(invalid="ignore"), warnings_off():
        med = np.nanmedian(ref, axis=0)
        sd = 1.4826 * np.nanmedian(np.abs(ref - med), axis=0)
        z = np.where(sd > 0, (step - med) / np.where(sd > 0, sd, 1), np.nan).astype(np.float32)

    out = os.path.join(root, "qc", f"jumps_{args.series}.nc")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with netCDF4.Dataset(out + ".part", "w") as ds:
        ds.createDimension("year", len(years))
        ds.createDimension("latitude", lat.size)
        ds.createDimension("longitude", lon.size)
        ds.createVariable("year", "i4", ("year",))[:] = years
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        ds.createVariable("is_join", "i1", ("year",))[:] = join.astype(np.int8)
        for name, arr, ln in (("step", step, "mean of 1 Jan (year) minus mean of 31 Dec (year - 1)"),
                              ("z", z, "robust z of step against the ordinary New Years, per grid point")):
            x = ds.createVariable(name, "f4", ("year", "latitude", "longitude"), zlib=True,
                                  complevel=4, fill_value=np.float32(np.nan))
            x.long_name = ln
            x[:] = arr
        for name, arr, ln in (("ordinary_median", med, "median step of the ordinary New Years"),
                              ("ordinary_sd", sd, "robust SD (1.4826 MAD) of the ordinary steps")):
            x = ds.createVariable(name, "f4", ("latitude", "longitude"), fill_value=np.float32(np.nan))
            x.long_name = ln
            x[:] = arr.astype(np.float32)
        ds.series = args.series
        ds.history = f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} gradpop {__version__} c20crv3.qc jumps"
    os.replace(out + ".part", out)

    print(f"gradpop {__version__} 20CRv3 QC jumps  series {args.series}  years {years[0]}-{years[-1]}")
    print(f"New Years without both files: {nmiss}")
    print("joins: share of grid points with |z| > 4, and the strongest point (lat, lon, step, z)")
    for k, y in enumerate(years):
        if not special[k] or not np.isfinite(z[k]).any():
            continue
        zk = z[k]
        share = np.nanmean(np.abs(zk) > Z_FLAG)
        i, j = np.unravel_index(np.nanargmax(np.abs(zk)), zk.shape)
        print(f"  {y}: {100 * share:5.1f} %   ({lat[i]:.0f}N, {lon[j]:.0f}E) step {step[k, i, j]:.4g}, z {zk[i, j]:.1f}")
    print(f"written: {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    return 0


class warnings_off:
    def __enter__(self):
        import warnings
        self._c = warnings.catch_warnings()
        self._c.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        return self._c.__exit__(*a)


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive-root", default=DEFAULT_ARCHIVE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("markers", help="Part A: done markers only")
    p = sub.add_parser("part", help="Part B: one decade (SGE task) or a year range")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", type=int, help=f"1..{N_DECADES}: 1 = 1836-1845, ..., 18 = 2006-2015")
    g.add_argument("--years", type=int, nargs=2, metavar=("Y0", "Y1"))
    sub.add_parser("merge", help="Part B: join the decades, steps, flags, report")
    p = sub.add_parser("jumps", help="maps of the New-Year step of one series")
    p.add_argument("--series", default="weasd", help="e.g. weasd, snod, icec, air_850 (default weasd)")
    p.add_argument("--first", type=int, default=FIRST + 1, help="first 1 January (default 1837)")
    p.add_argument("--last", type=int, default=LAST)
    args = ap.parse_args(argv)
    if paths.is_tmp(args.archive_root):
        print("never write to /tmp: give an --archive-root on Lustre", file=sys.stderr)
        return 2
    return {"markers": markers_main, "part": part_main, "merge": merge_main,
            "jumps": jumps_main}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
