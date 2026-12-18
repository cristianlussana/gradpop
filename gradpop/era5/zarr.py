"""ERA5 daily Zarr (anemoi) stores, as the NORA3 ones (gradpop.post.zarr).

  python3 -m gradpop.era5.zarr list
  python3 -m gradpop.era5.zarr recipe 0606 2021
  python3 -m gradpop.era5.zarr check 0606 2021
  python3 -m gradpop.era5.zarr stats [--dry-run]
  python3 -m gradpop.era5.zarr wg 0606

Run in the anemoi environment (source ~/etc/profile_anemoi.sh), as senorge2.
Builds go through sge/submit_era5_zarr.sh.

Stores: <archive>/zarr/daily/<def>/era5-0p25-bigeu-daily-<def>-<Y0>-<Y1>-v1.zarr
  decades as NORA3 (1941-1950, ..., 2021-2030); the first store starts on the
  first complete day (1940-01-02): label 1940-1950.
Statistics: all ERA5 days 1940-01-02 .. 2025-12-31 (decided 18 Dec 2026).
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import numpy as np

from .. import paths
from ..post import zarr as Z
from . import archive

# 6-hourly stamps of the archive: the first complete surface stamp (period ending
# 1940-01-01 06 UTC) and the last one present (move on when the archive grows;
# 2026-12-01 00 UTC needs December 2026).
FIRST_STAMP = dt.datetime(1940, 1, 1, 6)
LAST_STAMP = dt.datetime(2026, 11, 30, 18)
STATS_START = dt.date(1940, 1, 1)
STATS_END = dt.date(2025, 12, 31)
INVARIANT_DATE = "1940-01-01T00:00:00"


def _make_invariant(root):
    def make(out):
        import xarray as xr
        fields = {}
        for v in ("z", "lsm"):
            with xr.open_dataset(archive.nc_path(root, "const", v, 0, 0)) as ds:
                da = ds[v]
                for d in [d for d in da.dims if d not in ("latitude", "longitude")]:
                    da = da.isel({d: 0})
                da = da.drop_vars([c for c in da.coords if c not in ("latitude", "longitude")])
                fields[v] = da.astype("float32").load()
        ds = xr.Dataset(fields).expand_dims(time=[np.datetime64(INVARIANT_DATE, "s")])
        ds.attrs["comment"] = (f"ERA5 z (surface geopotential) and lsm with a time axis of one date "
                               f"({INVARIANT_DATE}), for anemoi-datasets (repeated_dates, mode constant)")
        ds.to_netcdf(out)
    return make


def config(root=None) -> Z.ZarrConfig:
    root = root or paths.era5_archive()
    return Z.ZarrConfig(
        prefix="era5",
        name_stem="era5-0p25-bigeu-daily",
        zarr_root=os.path.join(root, "zarr"),
        daily_root=os.path.join(root, "daily"),
        first_stamp=FIRST_STAMP,
        last_stamp=LAST_STAMP,
        decade_first_year=1941,
        stats_start=STATS_START,
        stats_end=STATS_END,
        invariant_date=INVARIANT_DATE,
        make_invariant=_make_invariant(root),
        description="ERA5 reanalysis (ECMWF / Copernicus C3S), 0.25 deg regular lat-lon grid, "
                    "bigeu box 85N-30N, 30W-65E (221 x 381 points).",
        wg_stream="ERA5_bigeu_daily",
    )


def main(argv=None):
    root = os.environ.get("GRADPOP_ERA5_ARCHIVE") or paths.era5_archive()
    return Z.main(config(root), argv, __doc__)


if __name__ == "__main__":
    sys.exit(main() or 0)
