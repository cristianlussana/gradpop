"""20CRv3 Zarr stores (gradpop.c20crv3.zarr): layout, recipe, invariant fields, scripts.
The build itself is the shared gradpop.post.zarr (tested with a real anemoi build in
tests/test_era5_zarr.py, in the anemoi venv)."""
import datetime as dt
import os
import subprocess

import numpy as np
import pytest

from gradpop.c20crv3 import catalog
from gradpop.c20crv3 import zarr as CZ
from gradpop.c20crv3.download import const_path
from gradpop.ncio import write_box
from gradpop.post import zarr as Z

ARCH = "/lustre/storeB/project/metkl/klinogrid/archive/20crv3/original_bigeu"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_store_layout():
    cfg = CZ.config(ARCH)
    want = ["1836-1850"] + [f"{y}-{y + 9}" for y in range(1851, 2012, 10)]
    for d in ("0606", "1818", "0000"):
        ss = Z.stores(cfg, d)
        assert [s.label for s in ss] == want and len(ss) == 18
        assert ss[0].start == dt.date(1836, 1, 2)
        assert ss[0].stats_start == dt.date(1836, 1, 2)
        assert ss[-1].stats_end == ss[-1].end
    assert Z.stores(cfg, "0606")[-1].end == dt.date(2015, 12, 31)
    assert Z.stores(cfg, "1818")[-1].end == dt.date(2015, 12, 31)
    assert Z.stores(cfg, "0000")[-1].end == dt.date(2015, 12, 30)    # needs 2016-01-01 00 UTC
    s = Z.find(cfg, "0606", "1951")
    assert s.name == "20crv3-1p0-bigeu-daily-0606-1951-1960-v1"
    assert str(s.path) == f"{ARCH}/zarr/daily/0606/20crv3-1p0-bigeu-daily-0606-1951-1960-v1.zarr"
    assert Z.find(cfg, "1818", "1836").ndays == (dt.date(1850, 12, 31) - dt.date(1836, 1, 2)).days + 1


def test_recipe_text():
    cfg = CZ.config(ARCH)
    s = Z.find(cfg, "0000", "1836")
    r = Z.recipe_text(s, cfg.invariant_path(), 4)
    assert "start: 1836-01-02T00:00:00" in r and "end: 1850-12-31T00:00:00" in r
    assert f"path: {ARCH}/daily/0000/sfc/{{date:strftime(%Y)}}/20crv3_daily_0000_sfc_" in r
    assert f"path: {ARCH}/daily/0000/pl/" in r
    assert "date: 1836-01-01T00:00:00" in r and "20crv3_invariant_for_anemoi.nc" in r
    assert "stream joins" in r


def test_invariant(tmp_path):
    xr = pytest.importorskip("xarray")
    root = str(tmp_path)
    lat, lon = np.arange(85.0, 29.0, -5.0), np.arange(-30.0, 66.0, 5.0)
    for key, val in (("hgt_sfc", 100.0), ("land", 1.0)):
        p = const_path(root, catalog.BY_KEY[key])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        write_box(p, dict(data=np.full((lat.size, lon.size), val, np.float32), times=None,
                          lat=lat, lon=lon, levels=None, attrs={}), key, "inst")
    out = tmp_path / "inv.nc"
    CZ.config(root).make_invariant(str(out))
    ds = xr.load_dataset(out)
    assert set(ds.data_vars) == {"z", "lsm"}
    assert ds["z"].dims == ("time", "latitude", "longitude")
    assert np.isclose(float(ds["z"][0, 0, 0]), 100.0 * 9.80665, rtol=1e-6)
    assert float(ds["lsm"].max()) == 1.0
    assert str(ds.time.values[0])[:10] == "1836-01-01"


@pytest.mark.parametrize("script", ["run_20crv3_zarr.sh", "submit_20crv3_zarr.sh",
                                    "run_20crv3_6h.sh", "run_20crv3_daily.sh"])
def test_scripts_parse(script):
    path = os.path.join(REPO, "sge", script)
    assert subprocess.run(["bash", "-n", path]).returncode == 0
    text = open(path).read()
    assert "NVE-Flom" in text or "submit" in script
    assert "senorge2" not in text and "gradpop.era5" not in text
    assert "Datakvalitet_og_romlig_analyse" not in text
