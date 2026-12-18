"""ERA5 archive layout: file and folder names (must match the existing archive).

  <root>/grib/<kind>/era5_<kind>_<YYYYMM>.grib            temporary download
  <root>/nc/<kind>/<var>/<YYYY>/era5_<kind>_<var>_<YYYYMM>.nc
  <root>/nc/const/era5_const_<var>.nc
  <root>/done/<kind>/<YYYY>/era5_<kind>_<YYYYMM>.done      month finished and checked
  <root>/done/const/era5_const_const.done
"""
from __future__ import annotations

import os


def ym(year: int, month: int) -> str:
    return f"{year}{month:02d}"


def grib_path(root, kind, year, month):
    tag = "const" if kind == "const" else ym(year, month)
    return os.path.join(root, "grib", kind, f"era5_{kind}_{tag}.grib")


def nc_path(root, kind, var, year, month):
    if kind == "const":
        return os.path.join(root, "nc", "const", f"era5_const_{var}.nc")
    return os.path.join(root, "nc", kind, var, f"{year}",
                        f"era5_{kind}_{var}_{ym(year, month)}.nc")


def done_path(root, kind, year, month):
    if kind == "const":
        return os.path.join(root, "done", "const", "era5_const_const.done")
    return os.path.join(root, "done", kind, f"{year}", f"era5_{kind}_{ym(year, month)}.done")


def is_done(root, kind, year, month) -> bool:
    return os.path.exists(done_path(root, kind, year, month))
