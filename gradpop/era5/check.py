"""ERA5 archive status: done / missing months per kind, tasks to resubmit.

  python3 -m gradpop.era5.check                  # 1940 .. now
  python3 -m gradpop.era5.check --years 2020 2026

Reads only the done markers and lists leftover GRIB / .part files.
Does not open or change any data file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys

from .. import paths
from . import archive, catalog
from .download import months_todo


def missing_months(root, kind, years, today=None):
    todo, _ = months_todo(years, range(1, 13), today)
    done = [(y, m) for y, m in todo if archive.is_done(root, kind, y, m)]
    miss = [(y, m) for y, m in todo if not archive.is_done(root, kind, y, m)]
    return done, miss


def format_missing(miss):
    """{year: 'all' or '01 02 ...'} lines, in year order."""
    by_year = {}
    for y, m in miss:
        by_year.setdefault(y, []).append(m)
    lines = []
    for y in sorted(by_year):
        ms = by_year[y]
        lines.append(f"{y}: all" if len(ms) == 12 else f"{y}: " + " ".join(f"{m:02d}" for m in ms))
    return lines


def leftovers(root):
    grib, part = [], []
    for d, _, files in os.walk(root):
        for f in files:
            if f.endswith(".part"):
                part.append(os.path.join(d, f))
            elif f.endswith(".grib"):
                grib.append(os.path.join(d, f))
    return sorted(grib), sorted(part)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs=2, metavar=("Y1", "Y2"),
                    default=[catalog.FIRST_YEAR, dt.date.today().year])
    ap.add_argument("--root", default=paths.era5_archive())
    ap.add_argument("--no-du", action="store_true", help="skip the disk-use line")
    a = ap.parse_args(argv)

    tasks = set()
    for kind in ("sfc", "plev"):
        done, miss = missing_months(a.root, kind, a.years)
        print(f"== {kind}: {len(done)} months done, {len(miss)} missing")
        for line in format_missing(miss):
            print(f"    {line}")
        tasks.update(catalog.task_of(kind, y) for y, _ in miss)
    print("== const:", "done" if archive.is_done(a.root, "const", 0, 0) else "MISSING")

    print("== tasks with missing months:", " ".join(map(str, sorted(tasks))) or "none")
    for lo, hi in _ranges(sorted(tasks)):
        print(f"   qsub -t {lo}-{hi} sge/run_era5.sh" if lo != hi
              else f"   qsub -t {lo} sge/run_era5.sh")

    grib, part = leftovers(a.root)
    print(f"== leftover files: GRIB {len(grib)} (converted on the next run), "
          f".part {len(part)} (incomplete; delete only when no job is running)")
    for f in grib + part:
        print(f"    {f}")
    if not a.no_du:
        try:
            du = subprocess.run(["du", "-sh", a.root], capture_output=True, text=True,
                                timeout=600).stdout.split()[0]
            print(f"== disk use: {du}")
        except Exception:
            pass
    return 0


def _ranges(nums):
    """[1,2,3,5,7,8] -> [(1,3),(5,5),(7,8)] (qsub takes one range per -t)."""
    out = []
    for n in nums:
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


if __name__ == "__main__":
    sys.exit(main())
