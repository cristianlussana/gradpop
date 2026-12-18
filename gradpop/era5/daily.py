"""ERA5 daily files (0606, 1818, 0000) from the 6-hourly archive, one month per run.

  python3 -m gradpop.era5.daily --month 2020-01               # one month, all definitions
  python3 -m gradpop.era5.daily --task 961                    # SGE: task 1 = 1940-01
  python3 -m gradpop.era5.daily --month 2020-01 --defs 0606 --kinds sfc
  python3 -m gradpop.era5.daily --task 961 --print-task       # which month a task is

Reads only the 6-hourly files (6h/sfc, nc/plev) and writes
  <archive>/daily/<def>/<sfc|pl>/YYYY/era5_daily_<def>_<kind>_YYYYMM.nc
Existing daily files are skipped unless --overwrite. Exit code 1 on errors.
"""
from __future__ import annotations

import argparse
import os
import resource
import sys
import time

from .. import paths
from ..post import daily as D
from . import products as P


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--month", help="YYYY-MM")
    g.add_argument("--task", type=int, help="SGE task: 1 = 1940-01")
    ap.add_argument("--print-task", action="store_true", help="print the month and exit")
    ap.add_argument("--defs", nargs="*", default=["0606", "1818", "0000"],
                    choices=["0606", "1818", "0000"])
    ap.add_argument("--kinds", nargs="*", default=["sfc", "pl"], choices=["sfc", "pl"])
    ap.add_argument("--root", default=paths.era5_archive(), help="ERA5 archive (source)")
    ap.add_argument("--out", help="output root (default <root>/daily)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    if a.task is not None:
        year, month = P.task_month(a.task)
    else:
        year, month = (int(x) for x in a.month.split("-"))
    if a.print_task:
        print(f"{year:04d}-{month:02d}")
        return 0
    out = a.out or P.daily_root(a.root)
    if paths.is_tmp(out):
        ap.error("never /tmp: choose an output folder on Lustre")

    t0 = time.time()
    log(f"{year:04d}-{month:02d}: defs {' '.join(a.defs)}, kinds {' '.join(a.kinds)}, "
        f"source {a.root}, out {out}")
    try:
        prod = P.product(a.root)
        written = D.run_month(prod, out, year, month, a.defs, a.kinds, a.overwrite, log=log)
    except Exception as e:
        log(f"{year:04d}-{month:02d}: FAILED: {e!r}")
        import traceback
        traceback.print_exc()
        return 1
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    log(f"{year:04d}-{month:02d}: done, {len(written)} files in {time.time() - t0:.0f} s, "
        f"peak memory {peak:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
