"""ERA5 Zarr stores (gradpop.post.zarr): store layout, recipe, statistics, WG config,
and (with anemoi-datasets installed, i.e. in the anemoi venv) a real build:
synthetic 6-hourly archive -> daily files -> recipe -> anemoi-datasets init / load /
finalise / copy (Zarr v3, shards) -> check against the daily files -> stats.
"""
import dataclasses
import datetime as dt
import os
import subprocess
import sys

import numpy as np
import pytest

from gradpop.era5 import zarr as EZ
from gradpop.post import zarr as Z

ARCH = "/lustre/storeB/project/metkl/senorge2/archive/era5/original_bigeu"


def test_store_layout_as_nora3():
    cfg = EZ.config(ARCH)
    for d in ("0606", "1818", "0000"):
        ss = Z.stores(cfg, d)
        assert [s.label for s in ss] == ["1940-1950", "1951-1960", "1961-1970", "1971-1980",
                                         "1981-1990", "1991-2000", "2001-2010", "2011-2020",
                                         "2021-2030"]
        assert ss[0].start == dt.date(1940, 1, 2)
        assert ss[0].stats_start == dt.date(1940, 1, 2) and ss[-2].stats_end == dt.date(2020, 12, 31)
        assert ss[-1].stats_end == dt.date(2025, 12, 31)
    assert Z.stores(cfg, "0606")[-1].end == dt.date(2026, 11, 30)
    assert Z.stores(cfg, "1818")[-1].end == dt.date(2026, 11, 30)
    assert Z.stores(cfg, "0000")[-1].end == dt.date(2026, 11, 29)
    s = Z.find(cfg, "0606", "2021")
    assert s.name == "era5-0p25-bigeu-daily-0606-2021-2030-v1"
    assert str(s.path) == f"{ARCH}/zarr/daily/0606/era5-0p25-bigeu-daily-0606-2021-2030-v1.zarr"
    assert Z.find(cfg, "1818", "1940-1950").ndays == (dt.date(1950, 12, 31) - dt.date(1940, 1, 2)).days + 1


def test_recipe_text():
    cfg = EZ.config(ARCH)
    s = Z.find(cfg, "0606", "1940")
    r = Z.recipe_text(s, cfg.invariant_path(), 4)
    assert "start: 1940-01-02T00:00:00" in r and "end: 1950-12-31T00:00:00" in r
    assert f"path: {ARCH}/daily/0606/sfc/{{date:strftime(%Y)}}/era5_daily_0606_sfc_" in r
    assert "date: 1940-01-01T00:00:00" in r and "era5_invariant_for_anemoi.nc" in r
    assert '"cname": "zstd", "clevel": 3, "shuffle": "bitshuffle"' in r
    assert "param: [cos_julian_day, sin_julian_day, cos_latitude" in r


def test_combine_exact():
    rng = np.random.default_rng(1)
    a, b = rng.normal(2, 3, (500, 4)), rng.normal(-1, 1, (300, 4))
    st = lambda x: {"mean": x.mean(0), "stdev": x.std(0), "minimum": x.min(0), "maximum": x.max(0)}  # noqa
    tot = Z.combine([(st(a), None, None, len(a), None), (st(b), None, None, len(b), None)])
    allx = np.vstack([a, b])
    np.testing.assert_allclose(tot["mean"], allx.mean(0))
    np.testing.assert_allclose(tot["stdev"], allx.std(0))
    np.testing.assert_allclose(tot["minimum"], allx.min(0))


def test_wg_text():
    cfg = EZ.config(ARCH)
    t = Z.wg_text(cfg, "0606", ["/a/x.zarr", "/a/y.zarr"])
    assert t.startswith("ERA5_bigeu_daily_0606 :") and "concat" in t and "'z', 'lsm'" in t
    assert "dataset : /a/x.zarr" in Z.wg_text(cfg, "0606", ["/a/x.zarr"])


# --------------------------------------------------------------------------- real build
anemoi = pytest.importorskip("anemoi.datasets", reason="anemoi-datasets not installed")


def _pinned(pkg):
    req = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "env", "requirements-anemoi.txt")
    for line in open(req):
        if line.startswith(pkg + "=="):
            return line.split("==")[1].strip()


# The real build needs the pinned anemoi environment (env/requirements-anemoi.txt);
# other anemoi-datasets versions (e.g. one in ~/.local of the module Python) name the
# pressure-level z and the constant z differently and fail at init.
_zarr = pytest.importorskip("zarr")
pytestmark_build = pytest.mark.skipif(
    anemoi.__version__ != _pinned("anemoi-datasets") or _zarr.__version__ != _pinned("zarr"),
    reason=f"needs the pinned anemoi venv (anemoi-datasets {_pinned('anemoi-datasets')}, "
           f"zarr {_pinned('zarr')}); found {anemoi.__version__}, {_zarr.__version__}")


def _write_archive(root):
    """6h/sfc, nc/plev and const for 1950-01..03 on a 3 x 4 grid, with spatial noise."""
    import pandas as pd
    import xarray as xr
    import era5_synth as S
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, (3, 4)).astype(np.float32)
    for y, m in [(1950, 1), (1950, 2), (1950, 3)]:
        S.write_6h_month(root, y, m)
        S.write_plev_month(root, y, m)
    # add spatial structure (constant fields would give zero statistics)
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.endswith(".nc"):
                continue
            p = os.path.join(dirpath, f)
            ds = xr.load_dataset(p)
            v = list(ds.data_vars)[0]
            scale = abs(float(ds[v].mean())) * 0.01 + 1e-6
            ds[v] = ds[v] + scale * noise
            ds.to_netcdf(p + ".new", encoding={"valid_time": {"units": "hours since 1900-01-01",
                                                              "dtype": "float64"}})
            os.replace(p + ".new", p)
    for v, val in (("z", 1000.0), ("lsm", 0.5)):
        p = os.path.join(root, "nc", "const", f"era5_const_{v}.nc")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        xr.Dataset({v: (("valid_time", "latitude", "longitude"),
                        (val + noise)[None].astype(np.float32))},
                   coords={"valid_time": pd.to_datetime(["1940-01-01"]), "latitude": S.LAT,
                           "longitude": S.LON}).to_netcdf(p)


def _ad(*args, cwd):
    r = subprocess.run([sys.executable, "-m", "gradpop.post.anemoi_cli", *args], cwd=cwd,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


@pytestmark_build
def test_real_build(tmp_path, capsys):
    from gradpop.era5 import products as P
    from gradpop.post import daily as D
    root = str(tmp_path / "arch")
    _write_archive(root)
    prod = P.product(root)
    for m in (1, 2, 3):
        D.run_month(prod, os.path.join(root, "daily"), 1950, m, log=lambda *a: None)
    cfg = dataclasses.replace(EZ.config(root), first_stamp=dt.datetime(1950, 1, 1, 6),
                              last_stamp=dt.datetime(1950, 3, 31, 18), decade_first_year=1951,
                              stats_start=dt.date(1950, 1, 1), stats_end=dt.date(1950, 3, 31))
    periods = "1950-01-02,1950-02-15"          # two stores, to test combined statistics
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    built = []
    for key in ("19500102", "19500215"):
        Z.main(cfg, ["--periods", periods, "recipe", "0606", key])
        s = Z.find(cfg, "0606", key, periods)
        s.build.parent.mkdir(parents=True, exist_ok=True)
        _ad("init", str(s.recipe), str(s.build), "--overwrite", cwd=repo)
        _ad("load", str(s.build), "--parts", "1/1", cwd=repo)
        assert Z.main(cfg, ["--periods", periods, "loaded", "0606", key]) == 0
        _ad("finalise", str(s.build), cwd=repo)
        _ad("copy", str(s.build), str(s.path), "--format", "zarr3", "--reshard", "10",
            "--block-size", "10", "--transfers", "1", cwd=repo)
        assert Z.main(cfg, ["--periods", periods, "check", "0606", key]) == 0
        built.append(s)
    out = capsys.readouterr().out
    assert "CHECK era5-0p25-bigeu-daily-0606-19500102-19500214-v1: OK" in out
    ds = anemoi.open_dataset(str(built[0].path))
    names = ds.variables
    assert len(names) == 22 + 7 * 8 + 2 + 6
    for n in ("t2m", "tp", "q2m", "wdir10", "t_850", "r_300", "cc_1000", "z", "lsm",
              "cos_julian_day"):
        assert n in names
    assert ds.shape[-1] == 12
    # combined statistics = statistics of the whole period
    Z.main(cfg, ["--periods", periods, "stats", "--defs", "0606"])
    import zarr
    g = [zarr.open_group(str(s.path), mode="r") for s in built]
    assert g[0].attrs["statistics_start_date"][:10] == "1950-01-02"
    assert g[0].attrs["statistics_end_date"][:10] == "1950-03-31"
    np.testing.assert_allclose(g[0]["mean"][:], g[1]["mean"][:])
    assert "decade_mean" in g[0]
    k = names.index("t2m")
    both = np.concatenate([anemoi.open_dataset(str(s.path))[:][:, k, 0, :].ravel() for s in built])
    assert g[0]["mean"][k] == pytest.approx(float(both.mean()), rel=1e-6)
    assert g[0]["stdev"][k] == pytest.approx(float(both.std()), rel=1e-4)
