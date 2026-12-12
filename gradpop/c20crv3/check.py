"""Which years / variables of the 20CRv3 archive are done, and what to resubmit.

Reads the done markers written by gradpop.c20crv3.download and prints:
  - one line per incomplete year (missing variables),
  - totals per kind,
  - the qsub lines to resubmit the tasks of incomplete years
    (one line per contiguous range of task ids; SGE takes one range per -t).
With --deep it also checks that the 12 monthly files of every done
variable-year exist.

Usage (PPI, repo folder):
    python3 -m gradpop.c20crv3.check
    python3 -m gradpop.c20crv3.check --first 1940 --last 2015 --deep
"""
from __future__ import annotations

import argparse
import os
import sys

from gradpop.c20crv3 import catalog
from gradpop.c20crv3.download import DEFAULT_ARCHIVE, const_path, done_path, month_path

SGE_SCRIPT = "sge/run_20crv3.sh"


def ranges(ids):
    """[1,2,3,7,9,10] -> [(1,3),(7,7),(9,10)]"""
    out = []
    for i in sorted(ids):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [tuple(r) for r in out]


def status(root, years, kinds, deep=False):
    """Return (missing: {year: [keys]}, bad: [messages], n_done: {kind: n})."""
    missing, bad = {}, []
    n_done = {k: 0 for k in kinds}
    for y in years:
        for k in kinds:
            if k == "const":
                continue
            for v in catalog.KINDS[k]:
                if os.path.exists(done_path(root, v, y)):
                    n_done[k] += 1
                    if deep:
                        for m in range(1, 13):
                            p = month_path(root, v, y, m)
                            if not os.path.exists(p):
                                bad.append(f"{v.key} {y}: done but {p} missing")
                else:
                    missing.setdefault(y, []).append(v.key)
    if "const" in kinds:
        for v in catalog.CONST:
            if os.path.exists(done_path(root, v)):
                n_done["const"] += 1
                if deep and not os.path.exists(const_path(root, v)):
                    bad.append(f"{v.key}: done but {const_path(root, v)} missing")
            else:
                missing.setdefault("const", []).append(v.key)
    return missing, bad, n_done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive-root", default=DEFAULT_ARCHIVE)
    ap.add_argument("--first", type=int, default=catalog.FIRST_YEAR)
    ap.add_argument("--last", type=int, default=catalog.LAST_YEAR)
    ap.add_argument("--kinds", nargs="+", default=["const", "sfc", "plev"], choices=["const", "sfc", "plev"])
    ap.add_argument("--deep", action="store_true", help="also check the monthly files of done variables")
    args = ap.parse_args(argv)

    years = [y for y in catalog.task_years() if args.first <= y <= args.last]
    missing, bad, n_done = status(args.archive_root, years, args.kinds, args.deep)

    print(f"archive: {args.archive_root}")
    print(f"years {args.first}-{args.last} ({len(years)}), kinds {' '.join(args.kinds)}")
    for k in args.kinds:
        n_all = len(catalog.KINDS[k]) * (1 if k == "const" else len(years))
        print(f"  {k:5s}: {n_done[k]:6d} / {n_all:6d} variable-years done")
    if "const" in missing:
        print(f"  const missing: {' '.join(missing['const'])} (rerun task 1 with --kinds const)")
    incomplete = sorted((y for y in missing if y != "const"), key=catalog.task_for_year)
    if incomplete:
        print(f"\nincomplete years: {len(incomplete)}")
        for y in incomplete:
            keys = missing[y]
            what = "all" if len(keys) == sum(len(catalog.KINDS[k]) for k in args.kinds if k != "const") \
                else " ".join(keys)
            print(f"  {y} (task {catalog.task_for_year(y):3d}): {what}")
        print("\nresubmit:")
        for a, b in ranges(catalog.task_for_year(y) for y in incomplete):
            print(f"  qsub -t {a}-{b} {SGE_SCRIPT}")
    else:
        print("\nall selected years complete")
    if bad:
        print(f"\n{len(bad)} problem(s):")
        for m in bad:
            print(f"  - {m}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
