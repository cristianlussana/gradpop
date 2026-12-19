"""20CRv3 3-hourly archive -> 6-hourly files (gradpop.c20crv3.sixh), synthetic data."""
import os

import netCDF4
import numpy as np
import pytest

from gradpop import paths
from gradpop.c20crv3 import catalog, sixh
from gradpop.c20crv3.download import month_path
from gradpop.ncio import write_box
from gradpop.timeaxis import month_bounds, to_datetime64

LAT = np.arange(85.0, 29.0, -5.0)
LON = np.arange(-30.0, 66.0, 5.0)
T0 = np.datetime64("1836-01-01T00:00:00", "s")
KEYS = ("air2m", "tmax2m", "apcp", "snod", "weasd", "tcdc", "lhtfl", "hgt")


def hours(t):
    return ((t - T0) / np.timedelta64(1, "h")).astype(np.float32)


def _field(key, t):
    """Values that encode the time: h = hours since 1836-01-01 00 UTC."""
    h = hours(t)[:, None, None]
    shp = (t.size, LAT.size, LON.size)
    if key in ("air2m", "tmax2m", "apcp"):
        return np.broadcast_to(h, shp).copy()
    if key == "snod":
        d = np.full(shp, 0.2, np.float32)
        d[:, :, LON < 0] = np.nan                 # "open water"
        d[:, 0, LON >= 0] = 0.005                 # thin snow
        return d
    if key == "weasd":
        return np.full(shp, 50.0, np.float32)
    if key == "tcdc":
        d = np.full(shp, 40.0, np.float32)
        d[:, 0, 0] = 100.5
        return d
    if key == "lhtfl":
        return np.full(shp, 100.0, np.float32)
    raise KeyError(key)


@pytest.fixture(autouse=True)
def allow_pytest_tmp(monkeypatch):
    monkeypatch.setattr(paths, "is_tmp", lambda p: False)


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("sixh_archive"))
    for (y, m) in ((1836, 1), (1836, 2)):
        a, b = month_bounds(y, m)
        t = np.arange(a, b, np.timedelta64(3 * 3600, "s"))
        for key in KEYS:
            v = catalog.BY_KEY[key]
            if v.kind_dir == "plev":
                h = np.broadcast_to(hours(t)[:, None, None, None], (t.size, 2, LAT.size, LON.size))
                res = dict(data=(h + np.array([0.0, 1000.0])[None, :, None, None]).astype(np.float32),
                           times=t, lat=LAT, lon=LON, levels=np.array([850.0, 500.0]), attrs={})
            else:
                res = dict(data=_field(key, t).astype(np.float32), times=t, lat=LAT, lon=LON,
                           levels=None, attrs={})
            out = month_path(root, v, y, m)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            # stored as in the archive: interval fields end-labelled
            write_box(out, res, key, v.kind, label="end" if v.kind != "inst" else None)
    return root


def read6(root, kind, name, y, m):
    with netCDF4.Dataset(sixh.sixh_path(root, kind, name, y, m)) as ds:
        t = to_datetime64(ds["time"][:], ds["time"].units)
        d = np.ma.filled(ds[name][:].astype(np.float32), np.nan)
        tb = ds["time_bnds"][:] if "time_bnds" in ds.variables else None
        att = {k: ds[name].getncattr(k) for k in ds[name].ncattrs()}
        return t, d, tb, att


def run(root, vars_, months=(1, 2), extra=()):
    return sixh.main(["--year", "1836", "--months", *map(str, months), "--vars", *vars_,
                      "--archive-root", root, *extra])


def test_catalogue():
    names = [o.name for o in sixh.OUT]
    assert len(names) == len(set(names)) == 23 + 6
    used = {k for o in sixh.OUT for k in o.inputs}
    assert used == {v.key for v in catalog.SFC + catalog.PLEVV}      # every archive field used
    assert all(o.rule in sixh.RULES for o in sixh.OUT)


def test_to6_rules():
    t3 = T0 + np.arange(8) * np.timedelta64(3 * 3600, "s")
    d3 = np.arange(8, dtype=np.float32)[:, None]
    st = T0 + np.arange(2) * np.timedelta64(6 * 3600, "s")           # 00, 06
    assert np.isnan(sixh.to6("sum2", t3, d3, st)[0, 0])               # needs 21 UTC before
    assert sixh.to6("inst", t3, d3, st)[1, 0] == 2
    assert sixh.to6("sum2", t3, d3, st)[1, 0] == 1 + 2
    assert sixh.to6("mean2", t3, d3, st)[1, 0] == 1.5
    assert sixh.to6("max2", t3, d3, st)[1, 0] == 2
    assert sixh.to6("min2", t3, d3, st)[1, 0] == 1


def test_month_files(archive, capsys):
    assert run(archive, ["t2m", "mx2t", "tp", "sde", "rsn", "tcc", "e", "slhf", "sd", "z"]) == 0
    out = capsys.readouterr().out
    assert "exit code 0" in out

    t, d, tb, att = read6(archive, "sfc", "tp", 1836, 2)
    assert t[0] == np.datetime64("1836-02-01T00") and t.size == 29 * 4
    assert (t.astype("datetime64[h]").astype(int) % 6 == 0).all()
    # 1 Feb 00 UTC: previous month's 21 UTC + 00 UTC (both end-labelled)
    h = hours(t[:1])[0]
    assert d[0, 0, 0] == (h - 3) + h
    assert d[1, 0, 0] == hours(t[1:2])[0] * 2 - 3
    assert tb is not None and tb.shape == (t.size, 2)
    assert tb[0, 1] - tb[0, 0] == 6.0                                   # hours
    assert "(T-6h, T]" in netCDF4.Dataset(sixh.sixh_path(archive, "sfc", "tp", 1836, 2)).time_convention

    t, d, tb, _ = read6(archive, "sfc", "t2m", 1836, 1)
    assert np.isnan(d[0]).all()                                          # 1836-01-01 00: no 1835
    assert d[1, 3, 3] == hours(t[1:2])[0] - 1.5
    assert t.size == 31 * 4

    _, d, tb, _ = read6(archive, "sfc", "sde", 1836, 1)
    assert tb is None                                                   # instantaneous
    assert (d[:, :, LON < 0] == 0).all() and np.isclose(d[5, 3, -1], 0.2)
    _, d, _, att = read6(archive, "sfc", "rsn", 1836, 1)
    assert np.isclose(d[5, 3, -1], 250.0)                               # 50 / 0.2
    assert (d[:, 0, LON >= 0] == 100).all()                             # snow < 1 cm
    assert (d[:, :, LON < 0] == 100).all()                              # open water
    assert att["units"] == "kg m-3"
    _, d, _, _ = read6(archive, "sfc", "tcc", 1836, 1)
    assert d[3, 0, 0] == 1.0 and np.isclose(d[3, 1, 1], 0.4)
    _, d, _, att = read6(archive, "sfc", "e", 1836, 1)
    assert np.isclose(d[3, 0, 0], -100 * 21600 / 2.501e6) and att["units"] == "kg m-2"
    _, d, _, _ = read6(archive, "sfc", "slhf", 1836, 1)
    assert np.isclose(d[3, 0, 0], -100 * 21600)
    _, d, _, att = read6(archive, "sfc", "sd", 1836, 1)
    assert (d == 50).all() and att["standard_name"] == "surface_snow_amount"

    t, d, _, att = read6(archive, "pl", "z", 1836, 1)
    assert d.shape == (124, 2, LAT.size, LON.size)
    assert np.isclose(d[2, 1, 0, 0], (hours(t[2:3])[0] + 1000) * 9.80665, rtol=1e-6)
    with netCDF4.Dataset(sixh.sixh_path(archive, "pl", "z", 1836, 1)) as ds:
        assert list(ds["level"][:]) == [850, 500]
        assert ds.production_stream == "1836-1840"


def test_skip_and_overwrite(archive, capsys):
    run(archive, ["tp"], months=(2,))
    p = sixh.sixh_path(archive, "sfc", "tp", 1836, 2)
    m = os.path.getmtime(p)
    capsys.readouterr()
    assert run(archive, ["tp"], months=(2,)) == 0
    assert "'skipped': 1" in capsys.readouterr().out
    assert os.path.getmtime(p) == m
    assert run(archive, ["tp"], months=(2,), extra=("--overwrite",)) == 0
    assert "'written': 1" in capsys.readouterr().out


def test_missing_input_fails_but_goes_on(archive, capsys):
    assert run(archive, ["tp", "msl"], months=(2,), extra=("--overwrite",)) == 1   # no prmsl
    out = capsys.readouterr().out
    assert "FAILED sfc/msl 1836-02" in out and "'written': 1" in out


def test_task_and_bad_args(archive, capsys):
    assert sixh.main(["--task", "0", "--archive-root", archive]) == 2
    with pytest.raises(SystemExit):
        sixh.main(["--year", "1836", "--vars", "nope", "--archive-root", archive])


def test_refuses_tmp(monkeypatch):
    monkeypatch.undo()
    assert sixh.main(["--year", "1836", "--archive-root", "/tmp/x"]) == 2
