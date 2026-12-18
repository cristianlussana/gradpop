"""Zarr (anemoi) datasets of the daily files, one store per day definition and decade.

Port of NORA3_postproc scripts/make_zarr.py (commit 400b92a), made generic: a
dataset gives a `ZarrConfig` (paths, first/last 6-hourly stamp, decades,
statistics period, invariant fields, names); the build steps, the recipe, the
statistics and the checks are the same as for NORA3.

Runs in the anemoi environment (Python >= 3.12, anemoi-datasets 0.5.52, zarr 3;
env/setup_anemoi_venv.sh), not in the module Python / era5 venv.

Stores (cfg.zarr_root):
  daily/<def>/<name>.zarr        Zarr v3, `shard_dates` dates per shard file
  build/<def>/<name>.zarr        temporary Zarr v2 store (anemoi-datasets init/load)
  recipes/<name>.yaml            recipe of each store
  aux/<prefix>_invariant_for_anemoi.nc   constant fields with a time axis of one date
  logs/<def>/                    logs of the SGE steps

Subcommands (python3 -m gradpop.<dataset>.zarr ...):
  list | recipe <def> <period> | paths <def> <period> | loaded <def> <period>
  check <def> <period> [--path] | stats [--defs] [--dry-run] | wg <def> [--dir] [--all]
<period> is the decade, given by its first year (e.g. 1941) or its label (1941-1950).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import daily as DY
from . import rules as R

COMPRESSOR = {"name": "blosc", "configuration": {"cname": "zstd", "clevel": 3,
                                                 "shuffle": "bitshuffle"}}
FORCINGS = ["cos_julian_day", "sin_julian_day", "cos_latitude", "sin_latitude",
            "cos_longitude", "sin_longitude"]
STATS = ("mean", "stdev", "minimum", "maximum")


@dataclass
class ZarrConfig:
    """What a dataset needs to tell the Zarr builder."""
    prefix: str                       # daily file prefix, e.g. "era5"
    name_stem: str                    # store names: <name_stem>-<def>-<label>-<version>
    zarr_root: str
    daily_root: str
    first_stamp: dt.datetime          # first 6-hourly stamp with complete days after it
    last_stamp: dt.datetime           # last 6-hourly stamp present (complete)
    decade_first_year: int            # decades y0..y0+9 from this year (e.g. 1941: 1941-1950)
    stats_start: dt.date
    stats_end: dt.date
    invariant_date: str               # date given to the constant fields
    make_invariant: Callable          # (path) -> writes the invariant file (time axis of one date)
    description: str                  # first lines of the recipe description
    wg_stream: str                    # e.g. "ERA5_bigeu_daily"
    version: str = "v1"
    shard_dates: int = 10
    constants: tuple = ("z", "lsm")
    forcings: list = field(default_factory=lambda: list(FORCINGS))

    def invariant_path(self) -> Path:
        return Path(self.zarr_root) / "aux" / f"{self.prefix}_invariant_for_anemoi.nc"


def day(s) -> dt.date:
    return s if isinstance(s, dt.date) and not isinstance(s, dt.datetime) else \
        dt.date.fromisoformat(str(s)[:10])


def first_day(cfg: ZarrConfig, defn: str) -> dt.date:
    """First day whose window starts at or after the first stamp."""
    d = cfg.first_stamp.date()
    while R.window(defn, d)[0] < cfg.first_stamp:
        d += dt.timedelta(days=1)
    return d


def last_day(cfg: ZarrConfig, defn: str) -> dt.date:
    """Last day whose window ends at or before the last stamp."""
    d = cfg.last_stamp.date()
    while R.window(defn, d)[1] > cfg.last_stamp:
        d -= dt.timedelta(days=1)
    return d


@dataclass
class Store:
    cfg: ZarrConfig
    defn: str
    label: str
    start: dt.date
    end: dt.date
    stats_start: dt.date | None
    stats_end: dt.date | None

    @property
    def name(self):
        return f"{self.cfg.name_stem}-{self.defn}-{self.label}-{self.cfg.version}"

    @property
    def path(self):
        return Path(self.cfg.zarr_root) / "daily" / self.defn / f"{self.name}.zarr"

    @property
    def build(self):
        return Path(self.cfg.zarr_root) / "build" / self.defn / f"{self.name}.zarr"

    @property
    def recipe(self):
        return Path(self.cfg.zarr_root) / "recipes" / f"{self.name}.yaml"

    @property
    def ndays(self):
        return (self.end - self.start).days + 1


def stores(cfg: ZarrConfig, defn: str, periods: str | None = None) -> list[Store]:
    """Decades (the first store starts at the first day; labels use the real first year),
    or the periods starting at the comma-separated dates `periods` (tests)."""
    first, last = first_day(cfg, defn), last_day(cfg, defn)
    if periods:
        starts = [day(x) for x in periods.split(",")]
        bounds = [(a, b - dt.timedelta(days=1), None) for a, b in zip(starts[:-1], starts[1:])]
        bounds.append((starts[-1], last, None))
    else:
        y0s = list(range(cfg.decade_first_year, last.year + 1, 10))
        bounds = []
        for i, y0 in enumerate(y0s):
            a = first if i == 0 else dt.date(y0, 1, 1)
            bounds.append((a, dt.date(y0 + 9, 12, 31), f"{a.year}-{y0 + 9}"))
    out = []
    for a, b, label in bounds:
        start, end = max(a, first), min(b, last)
        if start > end:
            continue
        ss, se = max(start, cfg.stats_start), min(end, cfg.stats_end)
        label = label or f"{a:%Y%m%d}-{b:%Y%m%d}"
        out.append(Store(cfg, defn, label, start, end,
                         ss if ss <= se else None, se if ss <= se else None))
    return out


def find(cfg, defn, key, periods=None) -> Store:
    for s in stores(cfg, defn, periods):
        if key in (s.label, s.label.split("-")[0]):
            return s
    sys.exit(f"no store for definition {defn} and period {key}")


# --------------------------------------------------------------------------- recipe
def invariant_file(cfg: ZarrConfig) -> Path:
    out = cfg.invariant_path()
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".nc.part")
        cfg.make_invariant(tmp)
        tmp.replace(out)
    return out


def recipe_text(s: Store, invariant: Path, group_by: int) -> str:
    cfg = s.cfg
    desc = R.DEFINITIONS[s.defn][2]
    nc = "{date:strftime(%Y)}/" + cfg.prefix + "_daily_" + s.defn + "_{kind}_{date:strftime(%Y%m)}.nc"
    sfc = f"{cfg.daily_root}/{s.defn}/sfc/" + nc.replace("{kind}", "sfc")
    pl = f"{cfg.daily_root}/{s.defn}/pl/" + nc.replace("{kind}", "pl")
    comp = json.dumps([COMPRESSOR])
    return f"""# Anemoi recipe written by gradpop.post.zarr. Do not edit: regenerate.
description: |
  {cfg.description} Daily aggregates, definition {s.defn}:
  {desc}. {s.start} to {s.end}.
  Constant fields {" and ".join(cfg.constants)}; forcings computed by anemoi.

name: {s.name}

dates:
  start: {s.start}T00:00:00
  end: {s.end}T00:00:00
  frequency: 24h

build:
  group_by: {group_by}

output:
  chunking: {{dates: 1}}
  compressors: {comp}

statistics:
  start: {s.stats_start}T00:00:00
  end: {s.stats_end}T00:00:00

input:
  join:
    - netcdf:
        path: {sfc}
    - netcdf:
        path: {pl}
    - repeated_dates:
        mode: constant
        date: {cfg.invariant_date}
        source:
          netcdf:
            path: {invariant}
    - forcings:
        template: ${{input.join.0.netcdf}}
        param: [{", ".join(cfg.forcings)}]
"""


def cmd_recipe(cfg, a):
    s = find(cfg, a.defn, a.period, a.periods)
    if s.stats_start is None:
        sys.exit(f"{s.name}: no day in the statistics period {cfg.stats_start}..{cfg.stats_end}")
    inv = invariant_file(cfg)
    s.recipe.parent.mkdir(parents=True, exist_ok=True)
    s.recipe.write_text(recipe_text(s, inv, a.group_by))
    print(s.recipe)


def cmd_paths(cfg, a):
    """Shell assignments for the job scripts: eval "$(... paths 0606 2021)"."""
    s = find(cfg, a.defn, a.period, a.periods)
    print(f"NAME={s.name}\nRECIPE={s.recipe}\nBUILD={s.build}\nFINAL={s.path}\n"
          f"TMPFINAL={s.path.parent / '.tmp' / s.path.name}\nNDAYS={s.ndays}\n"
          f"ROOT={cfg.zarr_root}\nSHARD={cfg.shard_dates}")


def cmd_loaded(cfg, a):
    """Are all chunks of the temporary Zarr v2 store written? (before finalise)"""
    s = find(cfg, a.defn, a.period, a.periods)
    meta = json.loads((s.build / "data" / ".zarray").read_text())
    shape, chunks = meta["shape"], meta["chunks"]
    per_date = int(np.prod([-(-x // c) for x, c in zip(shape[1:], chunks[1:])]))
    count = np.zeros(-(-shape[0] // chunks[0]), dtype=int)
    for f in (s.build / "data").iterdir():
        parts = f.name.split(".")
        if len(parts) == len(shape) and all(p.isdigit() for p in parts):
            count[int(parts[0])] += 1
    bad = np.flatnonzero(count < per_date)
    print(f"{s.build}: {len(count)} date chunks x {per_date} grid chunks; incomplete: {len(bad)}")
    if len(bad):
        runs, start = [], bad[0]
        for x, y in zip(bad[:-1], bad[1:]):
            if y != x + 1:
                runs.append((start, x))
                start = y
        runs.append((start, bad[-1]))
        for x, y in runs[:20]:
            print(f"   missing dates {s.start + dt.timedelta(days=int(x))} .. "
                  f"{s.start + dt.timedelta(days=int(y))} (index {x}-{y})")
        print(f"LOADED {s.name}: NO")
        return 1
    print(f"LOADED {s.name}: OK")
    return 0


def _nfiles(p: Path) -> int:
    return sum(1 for _ in p.rglob("*")) if p.exists() else 0


def cmd_list(cfg, a):
    for defn in a.defs:
        for s in stores(cfg, defn, a.periods):
            state = "done" if (s.path / "zarr.json").exists() else (
                "building" if s.build.exists() else "missing")
            stats = ""
            if state == "done":
                import zarr
                at = zarr.open_group(str(s.path), mode="r").attrs
                stats = (f"stats {at.get('statistics_start_date', '?')[:10]}.."
                         f"{at.get('statistics_end_date', '?')[:10]}")
            print(f"{s.defn} {s.label}  {s.start}..{s.end} ({s.ndays:4d} days)  {state:8s}  "
                  f"files {_nfiles(s.path) if state == 'done' else _nfiles(s.build):6d}  {stats}  {s.path}")


# --------------------------------------------------------------------------- check
def cmd_check(cfg, a):
    """Dates, variables and values of a store against the daily NetCDF files."""
    import netCDF4
    from anemoi.datasets import open_dataset

    s = find(cfg, a.defn, a.period, a.periods)
    path = Path(a.path) if a.path else s.path
    ds = open_dataset(str(path))
    problems = []
    dates = ds.dates.astype("datetime64[D]").astype(object)
    if dates[0] != s.start or dates[-1] != s.end or len(dates) != s.ndays:
        problems.append(f"dates {dates[0]}..{dates[-1]} ({len(dates)}) != {s.start}..{s.end} ({s.ndays})")
    if len(getattr(ds, "missing", [])):
        problems.append(f"missing dates: {sorted(ds.missing)[:5]}")
    names = ds.variables
    for want in [*cfg.constants, *cfg.forcings, "t2m", "tp", "t_850"]:
        if want not in names:
            problems.append(f"variable {want} missing")
    tv = ds.typed_variables
    for n in cfg.constants:
        if n in tv and not tv[n].is_constant_in_time:
            problems.append(f"{n} is not constant in time")
    for n in cfg.forcings:
        if n in tv and not tv[n].is_computed_forcing:
            problems.append(f"{n} is not a computed forcing")
    print(f"{path}: {len(names)} variables, {len(dates)} dates, grid {ds.shape[-1]} points")

    rng = np.random.default_rng(0)
    picks = sorted({0, len(dates) - 1, *rng.integers(0, len(dates), a.ndates).tolist()})
    nmax = 0.0
    for i in picks:
        d = dates[i]
        row = ds[i][:, 0, :]
        for kind in ("sfc", "pl"):
            f = DY.daily_path(cfg.daily_root, cfg.prefix, s.defn, kind, d.year, d.month)
            with netCDF4.Dataset(f) as nc:
                t = netCDF4.num2date(nc.variables["time"][:], nc.variables["time"].units,
                                     nc.variables["time"].calendar)
                k = [j for j, x in enumerate(t) if (x.year, x.month, x.day) == (d.year, d.month, d.day)][0]
                for v, var in nc.variables.items():
                    if var.ndim < 3 or v in ("time_bnds",):
                        continue
                    if var.ndim == 3:
                        pairs = [(v, var[k])]
                    else:
                        lev = nc.variables["pressure_level"][:]
                        pairs = [(f"{v}_{int(p)}", var[k, j]) for j, p in enumerate(lev)]
                    for name, arr in pairs:
                        ref = np.asarray(arr, dtype=np.float32).ravel()
                        got = row[names.index(name)]
                        err = float(np.max(np.abs(got - ref)))
                        nmax = max(nmax, err / max(float(np.max(np.abs(ref))), 1e-30))
                        if err > 1e-6 * max(float(np.max(np.abs(ref))), 1.0):
                            problems.append(f"{d} {name}: max difference {err}")
    print(f"values of {len(picks)} dates compared with the NetCDF files: "
          f"max relative difference {nmax:.2e}")
    print(f"CHECK {s.name}: " + ("OK" if not problems else f"{len(problems)} PROBLEMS"))
    for p in problems[:50]:
        print("  " + p)
    return 0 if not problems else 1


# --------------------------------------------------------------------------- statistics
def own_statistics(path: Path):
    """Statistics of the store's own period (kept in decade_* once combined ones are written)."""
    import zarr
    g = zarr.open_group(str(path), mode="r")
    at = g.attrs
    if "decade_mean" in g:
        st = {k: np.asarray(g[f"decade_{k}"][:], dtype=np.float64) for k in STATS}
        s0, s1 = at["decade_statistics_start_date"], at["decade_statistics_end_date"]
    else:
        st = {k: np.asarray(g[k][:], dtype=np.float64) for k in STATS}
        s0, s1 = at["statistics_start_date"], at["statistics_end_date"]
    if at.get("missing_dates"):
        raise ValueError(f"{path}: missing dates {at['missing_dates'][:5]}; counts would be wrong")
    ncell = g["data"].shape[-1] * g["data"].shape[2]
    n = ((day(s1) - day(s0)).days + 1) * ncell          # no NaN in the data (allow_nans false)
    return st, day(s0), day(s1), n, list(at["variables"])


def combine(parts):
    """Exact combination of (mean, population stdev, min, max, count) of disjoint periods."""
    n = np.array([p[3] for p in parts], dtype=np.float64)[:, None]
    mean = np.array([p[0]["mean"] for p in parts])
    var = np.array([p[0]["stdev"] for p in parts]) ** 2
    N = n.sum()
    M = (n * mean).sum(axis=0) / N
    m2 = (n * var).sum(axis=0) + (n * (mean - M) ** 2).sum(axis=0)
    return {"mean": M, "stdev": np.sqrt(m2 / N),
            "minimum": np.min([p[0]["minimum"] for p in parts], axis=0),
            "maximum": np.max([p[0]["maximum"] for p in parts], axis=0)}


def cmd_stats(cfg, a):
    import zarr
    for defn in a.defs:
        ss = [s for s in stores(cfg, defn, a.periods) if s.stats_start]
        missing = [s.name for s in ss if not (s.path / "zarr.json").exists()]
        if missing:
            sys.exit(f"{defn}: stores not built yet: {missing}")
        parts = [own_statistics(s.path) for s in ss]
        for s, p in zip(ss, parts):
            if (p[1], p[2]) != (s.stats_start, s.stats_end):
                sys.exit(f"{s.path}: own statistics {p[1]}..{p[2]} != expected "
                         f"{s.stats_start}..{s.stats_end}")
            if p[4] != parts[0][4]:
                sys.exit(f"{s.path}: variables differ from {ss[0].path}")
        days = sorted((p[1], p[2]) for p in parts)
        for x, y in zip(days[:-1], days[1:]):
            if x[1] + dt.timedelta(days=1) != y[0]:
                sys.exit(f"{defn}: gap or overlap in the statistics periods: {x} {y}")
        tot = combine(parts)
        s0, s1 = days[0][0], days[-1][1]
        print(f"{defn}: statistics {s0}..{s1} from {len(parts)} stores")
        for name, m, sd in list(zip(parts[0][4], tot["mean"], tot["stdev"]))[
                :: max(1, len(tot["mean"]) // 8)]:
            print(f"   {name:16s} mean {m: .4g}  stdev {sd:.4g}")
        if a.dry_run:
            continue
        for s, p in zip(ss, parts):
            g = zarr.open_group(str(s.path), mode="r+")
            if "decade_mean" not in g:
                for k in STATS:
                    g.create_array(f"decade_{k}", data=p[0][k])
                g.attrs.update(decade_statistics_start_date=f"{p[1]}T00:00:00",
                               decade_statistics_end_date=f"{p[2]}T00:00:00")
            for k in STATS:
                g[k][:] = tot[k]
            g.attrs.update(statistics_start_date=f"{s0}T00:00:00",
                           statistics_end_date=f"{s1}T00:00:00",
                           statistics_comment=(f"combined from the {len(ss)} {defn} stores "
                                               f"{ss[0].label} to {ss[-1].label} (gradpop.post.zarr "
                                               f"stats); the store's own statistics are in decade_*"))
            print(f"   written into {s.path}")


# --------------------------------------------------------------------------- WeatherGenerator
def wg_text(cfg, defn, paths):
    if len(paths) == 1:                     # anemoi's concat needs at least two datasets
        dataset = f"    dataset : {paths[0]}"
    else:
        dataset = "    dataset :\n      concat :\n" + "\n".join(f"        - {x}" for x in paths)
    geo = ", ".join(f"'{x}'" for x in [*cfg.constants, "cos_latitude", "sin_latitude",
                                        "cos_longitude", "sin_longitude",
                                        "cos_julian_day", "sin_julian_day"])
    return f"""{cfg.wg_stream}_{defn} :
  type : anemoi
  anemoi_config :
{dataset}
  frequency : 24:00:00
  geoinfo_channels : [{geo}]"""


def cmd_wg(cfg, a):
    ss = stores(cfg, a.defn, a.periods)
    done = [s for s in ss if (s.path / "zarr.json").exists() or a.all]
    if not done:
        sys.exit(f"no {a.defn} store built yet (--all to list them anyway)")
    paths = [str(Path(a.dir) / s.path.name) if a.dir else str(s.path) for s in done]
    print(wg_text(cfg, a.defn, paths))


def main(cfg: ZarrConfig, argv=None, doc=__doc__):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--periods", help="start dates of the stores, comma-separated (tests)")
    sub = p.add_subparsers(dest="cmd", required=True)
    defs = list(R.DEFINITIONS)
    q = sub.add_parser("list")
    q.add_argument("--defs", nargs="+", default=defs)
    q = sub.add_parser("recipe")
    q.add_argument("defn")
    q.add_argument("period")
    q.add_argument("--group-by", type=int, default=4, help="dates read and written together")
    for c in ("paths", "loaded"):
        q = sub.add_parser(c)
        q.add_argument("defn")
        q.add_argument("period")
    q = sub.add_parser("check")
    q.add_argument("defn")
    q.add_argument("period")
    q.add_argument("--path", help="store to check (default: the final store)")
    q.add_argument("--ndates", type=int, default=3, help="random dates compared (plus first and last)")
    q = sub.add_parser("stats")
    q.add_argument("--defs", nargs="+", default=defs)
    q.add_argument("--dry-run", action="store_true")
    q = sub.add_parser("wg")
    q.add_argument("defn")
    q.add_argument("--all", action="store_true", help="also stores not built yet")
    q.add_argument("--dir", help="folder of the stores where the WeatherGenerator runs")
    a = p.parse_args(argv)
    return {"list": cmd_list, "recipe": cmd_recipe, "paths": cmd_paths, "loaded": cmd_loaded,
            "check": cmd_check, "stats": cmd_stats, "wg": cmd_wg}[a.cmd](cfg, a)
