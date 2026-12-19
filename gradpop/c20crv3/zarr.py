"""20CRv3 daily Zarr (anemoi) stores, as the NORA3 and ERA5 ones (gradpop.post.zarr).

  python3 -m gradpop.c20crv3.zarr list
  python3 -m gradpop.c20crv3.zarr recipe 0606 1951
  python3 -m gradpop.c20crv3.zarr check 0606 1951
  python3 -m gradpop.c20crv3.zarr stats [--dry-run]
  python3 -m gradpop.c20crv3.zarr wg 0606

Run in the anemoi environment (source ~/etc/profile_anemoi.sh), as klinogrid.
Builds go through sge/submit_20crv3_zarr.sh.

Stores: <archive>/zarr/daily/<def>/20crv3-1p0-bigeu-daily-<def>-<Y0>-<Y1>-v1.zarr
  decades as NORA3 (1851-1860, ..., 2011-2020; the last ends 2015-12-31); the
  first store holds the 15 years from the first complete day (1836-01-02):
  label 1836-1850. 18 stores per definition.
Statistics: all 20CRv3 days 1836-01-02 .. 2015-12-31 (decided 19 Dec 2026).
Constants: z = surface geopotential (hgt_sfc x 9.80665), lsm = land (0/1).
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import numpy as np

from ..post import zarr as Z
from . import catalog
from .download import DEFAULT_ARCHIVE, const_path

# 6-hourly stamps of the 6h files: the first complete period stamp (1836-01-01 06;
# 00 UTC has no 1835 value) and the last one (2015-12-31 18 UTC).
FIRST_STAMP = dt.datetime(1836, 1, 1, 6)
LAST_STAMP = dt.datetime(2015, 12, 31, 18)
STATS_START = dt.date(1836, 1, 1)
STATS_END = dt.date(2015, 12, 31)
INVARIANT_DATE = "1836-01-01T00:00:00"
G = 9.80665


def _make_invariant(root):
    def make(out):
        import xarray as xr
        fields = {}
        for name, key, scale in (("z", "hgt_sfc", G), ("lsm", "land", 1.0)):
            with xr.open_dataset(const_path(root, catalog.BY_KEY[key])) as ds:
                da = ds[key]
                for d in [d for d in da.dims if d not in ("latitude", "longitude")]:
                    da = da.isel({d: 0})
                da = da.drop_vars([c for c in da.coords if c not in ("latitude", "longitude")])
                fields[name] = (da.astype("float32") * np.float32(scale)).load()
        fields["z"].attrs = {"units": "m2 s-2", "long_name": "surface geopotential",
                             "comment": f"20CRv3 hgt.sfc x {G}"}
        fields["lsm"].attrs = {"units": "1", "long_name": "land-sea mask (20CRv3 land)"}
        ds = xr.Dataset(fields).expand_dims(time=[np.datetime64(INVARIANT_DATE, "s")])
        ds.attrs["comment"] = (f"20CRv3 z (surface geopotential) and lsm with a time axis of one "
                               f"date ({INVARIANT_DATE}), for anemoi-datasets (repeated_dates, "
                               "mode constant)")
        ds.to_netcdf(out)
    return make


def config(root=None) -> Z.ZarrConfig:
    root = root or DEFAULT_ARCHIVE
    return Z.ZarrConfig(
        prefix="20crv3",
        name_stem="20crv3-1p0-bigeu-daily",
        zarr_root=os.path.join(root, "zarr"),
        daily_root=os.path.join(root, "daily"),
        first_stamp=FIRST_STAMP,
        last_stamp=LAST_STAMP,
        decade_first_year=1841,
        stats_start=STATS_START,
        stats_end=STATS_END,
        invariant_date=INVARIANT_DATE,
        make_invariant=_make_invariant(root),
        description="NOAA-CIRES-DOE Twentieth Century Reanalysis version 3 (20CRv3), ensemble mean, "
                    "1 deg regular lat-lon grid, bigeu box 85N-30N, 30W-65E (56 x 96 points); "
                    "stream joins on 1 January of years ending in 1 and 6.",
        wg_stream="20CRv3_bigeu_daily",
    )


def main(argv=None):
    root = os.environ.get("GRADPOP_20CRV3_ARCHIVE") or DEFAULT_ARCHIVE
    return Z.main(config(root), argv, __doc__)


if __name__ == "__main__":
    sys.exit(main() or 0)
