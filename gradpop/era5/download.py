"""ERA5 monthly downloader: CDS (GRIB) -> NetCDF archive, resumable.

One CDS request per month and kind (all variables together). Months with a
done marker are skipped; a GRIB already on disk is converted without
downloading again; NetCDF files that exist are kept. Nothing in the archive
is ever deleted or overwritten (only the temporary GRIB after conversion).

Download and conversion run as a pipeline: the next CDS request is sent while
the previous month is converted; at most MAX_PENDING unconverted GRIB files.

  python3 -m gradpop.era5.download --task 1               # SGE task (kind + years)
  python3 -m gradpop.era5.download --kind sfc --years 2020 2020 --months 1
  python3 -m gradpop.era5.download --kind const
  python3 -m gradpop.era5.download --task 1 --print-task  # what a task does
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from .. import paths
from ..domain import BIGEU, Box
from . import archive, catalog, cds

MAX_PENDING = 2


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def months_todo(years, months, today=None):
    """(year, month) pairs whose month ended at least ERA5T_LAG_DAYS ago."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    limit = today - dt.timedelta(days=catalog.ERA5T_LAG_DAYS)
    todo, skipped = [], []
    for y in range(years[0], years[1] + 1):
        for m in months:
            last = dt.date(y, m, calendar.monthrange(y, m)[1])
            (todo if last <= limit else skipped).append((y, m))
    return todo, skipped


class Runner:
    """Download + convert months of one kind into the archive at `root`."""

    def __init__(self, root, kind, variables=None, levels=None, times=None,
                 box: Box = BIGEU, jobs=1, keep_grib=False, convert_only=False,
                 retrieve=cds.retrieve):
        self.root, self.kind = root, kind
        self.variables = variables or catalog.cds_names(kind)
        self.levels, self.times, self.box = levels, times, box
        self.jobs, self.keep_grib, self.convert_only = jobs, keep_grib, convert_only
        self.retrieve = retrieve           # replaced by a fake in the tests
        self.failed, self.ok = [], []
        self._lock = threading.Lock()
        self._pending = threading.BoundedSemaphore(MAX_PENDING)

    def label(self, y, m):
        return "const" if self.kind == "const" else archive.ym(y, m)

    def fetch(self, y, m):
        """Download one month if needed. True if there is a GRIB to convert."""
        if archive.is_done(self.root, self.kind, y, m):
            return False
        fgrib = archive.grib_path(self.root, self.kind, y, m)
        if os.path.exists(fgrib) and os.path.getsize(fgrib) > 0:
            return True
        if self.convert_only:
            log(f"{self.label(y, m)}: no GRIB")
            return False
        req = cds.request(self.kind, y, m, self.variables, self.levels, self.times, self.box)
        t0 = time.time()
        log(f"{self.label(y, m)}: requesting")
        self.retrieve(self.kind, req, fgrib)
        log(f"{self.label(y, m)}: downloaded {os.path.getsize(fgrib) / 1e6:.0f} MB "
            f"in {time.time() - t0:.0f} s")
        return True

    def finish(self, y, m):
        """Convert, write the done marker, delete the temporary GRIB."""
        fgrib = archive.grib_path(self.root, self.kind, y, m)
        t0 = time.time()
        w = cds.convert(fgrib, self.root, self.kind, y, m,
                        nvars=len(self.variables), times=self.times)
        log(f"{self.label(y, m)}: NetCDF in {time.time() - t0:.0f} s: "
            f"{' '.join(w) if w else '(all exist)'}")
        fdone = archive.done_path(self.root, self.kind, y, m)
        os.makedirs(os.path.dirname(fdone), exist_ok=True)
        with open(fdone, "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        if not self.keep_grib:
            os.remove(fgrib)

    def _fail(self, y, m, what, e):
        with self._lock:
            self.failed.append(self.label(y, m))
        log(f"{self.label(y, m)}: {what} FAILED: {e!r}")
        traceback.print_exc()
        sys.stdout.flush()

    def _pipeline(self, y, m, cv):
        self._pending.acquire()
        try:
            has_grib = self.fetch(y, m)
        except Exception as e:
            self._pending.release()
            self._fail(y, m, "download", e)
            return
        if not has_grib:
            self._pending.release()
            return

        def conv():
            try:
                self.finish(y, m)
                with self._lock:
                    self.ok.append(self.label(y, m))
            except Exception as e:      # reported at once; GRIB kept for a rerun
                self._fail(y, m, "conversion", e)
            finally:
                self._pending.release()
        cv.submit(conv)

    def run(self, todo):
        with ThreadPoolExecutor(max_workers=1) as cv:
            with ThreadPoolExecutor(max_workers=self.jobs) as dl:
                for y, m in todo:
                    dl.submit(self._pipeline, y, m, cv)
        return not self.failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", type=int, help="SGE task: sets --kind and --years")
    ap.add_argument("--print-task", action="store_true", help="print kind and years, exit")
    ap.add_argument("--kind", choices=["sfc", "plev", "const"])
    ap.add_argument("--years", type=int, nargs=2, metavar=("Y1", "Y2"))
    ap.add_argument("--months", type=int, nargs="*", default=list(range(1, 13)))
    ap.add_argument("--variables", nargs="*", help="CDS names (default: catalog)")
    ap.add_argument("--levels", nargs="*", help="pressure levels (default: catalog)")
    ap.add_argument("--times", nargs="*", help="hours, e.g. 0 6 12 18 (default: catalog)")
    ap.add_argument("--area", type=float, nargs=4, metavar=("N", "W", "S", "E"),
                    help="other box (tests only; refused for the archive)")
    ap.add_argument("--outdir", default=paths.era5_archive(), help="archive root")
    ap.add_argument("--jobs", type=int, default=1, help="parallel CDS requests")
    ap.add_argument("--keep-grib", action="store_true", help="keep GRIB after conversion")
    ap.add_argument("--convert-only", action="store_true",
                    help="only convert GRIB files already on disk")
    a = ap.parse_args(argv)

    if a.task is not None:
        t = catalog.task(a.task)
        a.kind, a.years = t.kind, [t.first_year, t.last_year]
        if a.print_task:
            print(t.kind, t.first_year, t.last_year)
            return 0
    if a.kind is None:
        ap.error("--kind or --task is required")
    if a.kind != "const" and not a.years:
        ap.error("--years is required for sfc/plev")
    if paths.is_tmp(a.outdir):
        ap.error("never /tmp: choose an output folder on Lustre")
    box = BIGEU
    if a.area:
        if os.path.realpath(a.outdir) == os.path.realpath(paths.era5_archive()):
            ap.error("--area is not allowed for the archive (its grid must not change)")
        box = Box("custom", north=a.area[0], west=a.area[1], south=a.area[2], east=a.area[3])
    times = [f"{int(h):02d}:00" for h in a.times] if a.times else None

    if a.kind == "const":
        todo = [(catalog.FIRST_YEAR, 1)]
    else:
        todo, skipped = months_todo(a.years, a.months)
        if skipped:
            log(f"skipping {len(skipped)} month(s) not yet complete in ERA5/ERA5T "
                f"(from {archive.ym(*skipped[0])})")
    variables = a.variables or catalog.cds_names(a.kind)
    nlev = len(a.levels or catalog.PLEV_LEVELS) if a.kind == "plev" else 1
    log(f"{a.kind}: {len(todo)} months, {len(variables)} vars, {nlev} levels, "
        f"{len(times or catalog.TIMES[a.kind])} times/day, area={box.cds_area}, "
        f"jobs={a.jobs}, outdir={a.outdir}")

    r = Runner(a.outdir, a.kind, variables, a.levels, times, box, a.jobs,
               a.keep_grib, a.convert_only)
    r.run(todo)
    log(f"finished: {len(r.ok)} ok, {len(r.failed)} failed "
        f"{sorted(r.failed) if r.failed else ''}")
    return 1 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())
