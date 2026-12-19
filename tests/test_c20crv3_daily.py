"""20CRv3 daily files from 6-hourly files (gradpop.c20crv3.daily), synthetic data."""
import datetime as dt
import os

import netCDF4
import numpy as np
import pytest

from gradpop import paths
from gradpop.c20crv3 import daily, sixh
from gradpop.ncio import write_box
from gradpop.post import daily as D
from gradpop.post import derive as DV
from gradpop.timeaxis import to_datetime64

LAT = np.arange(85.0, 29.0, -5.0)
LON = np.arange(-30.0, 66.0, 5.0)
LEV_FILE = [1000.0, 975.0, 950.0, 925.0, 900.0, 850.0, 700.0, 500.0, 300.0]   # archive order
T0 = np.datetime64("1836-01-01T00:00:00", "s")
CONST = {"tp": 1.0, "ssrd": 6.0e5, "u10": 3.0, "v10": 4.0, "sd": 20.0, "msl": 101000.0,
         "q": 0.005, "t": 270.0}


def _value(o, t):
    h = ((t - T0) / np.timedelta64(1, "h")).astype(np.float32)
    shp = (t.size, LAT.size, LON.size)
    if o.name == "t2m":
        d = np.broadcast_to(h[:, None, None], shp).copy()
        if t[0] == T0:
            d[0] = np.nan                         # as sixh: no 1835 data
        return d
    if o.kind == "pl":
        base = np.full((t.size, len(LEV_FILE), LAT.size, LON.size), CONST.get(o.name, 1.0), np.float32)
        if o.name == "z":                          # z depends on the level: 1000 hPa = 1000
            base[:] = np.array(LEV_FILE, np.float32)[None, :, None, None]
        return base
    return np.full(shp, CONST.get(o.name, 2.0), np.float32)


@pytest.fixture(autouse=True)
def allow_pytest_tmp(monkeypatch):
    monkeypatch.setattr(paths, "is_tmp", lambda p: False)


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("daily_archive"))
    for y, m in ((1836, 1), (1836, 2), (1836, 3)):
        t = sixh.stamps6(y, m)
        for o in sixh.OUT:
            res = dict(data=_value(o, t), times=t, lat=LAT, lon=LON,
                       levels=np.array(LEV_FILE) if o.kind == "pl" else None, attrs={"units": o.units})
            out = sixh.sixh_path(root, o.kind, o.name, y, m)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            write_box(out, res, o.name, "accum" if o.period else "inst",
                      label="end" if o.period else None, step_hours=6.0)
    return root


def test_variables_cover_6h():
    names6 = {o.name for o in sixh.OUT}
    used = {i for v in daily.VARIABLES for i in v.inputs}
    assert used == names6
    assert {v.name for v in daily.SFC} >= {"t2m", "tp", "sd", "si10", "wdir10", "rsn"}
    assert daily.LEVELS_HPA == [300, 500, 700, 850, 900, 925, 950, 975, 1000]


def test_reader_levels_and_missing(archive):
    r = daily.Reader(archive)
    st = [dt.datetime(1836, 1, 31, 18), dt.datetime(1836, 2, 1, 0), dt.datetime(1836, 4, 1, 0)]
    z = r("pl", "z", st)
    assert z.shape == (3, 9, LAT.size, LON.size)
    assert list(z[0, :, 0, 0]) == daily.LEVELS_HPA                 # reordered 300 .. 1000
    assert np.isnan(z[2]).all()                                    # April not there
    t2m = r("sfc", "t2m", st)
    assert t2m[1, 0, 0] == 31 * 24


def test_month(archive, capsys):
    assert daily.main(["--year", "1836", "--months", "1", "2", "--archive-root", archive]) == 0
    out = capsys.readouterr().out
    assert "exit code 0" in out
    root = os.path.join(archive, "daily")

    f = D.daily_path(root, "20crv3", "0606", "sfc", 1836, 1)
    with netCDF4.Dataset(f) as ds:
        days = to_datetime64(ds["time"][:], ds["time"].units)
        assert days[0] == np.datetime64("1836-01-02")             # 1 Jan needs 1835-12-31 06
        assert days.size == 30
        # day 2 Jan (0606): t2m mean4 of 1 Jan 12, 18, 2 Jan 00, 06 = hours 12..30
        assert np.isclose(ds["t2m"][0, 0, 0], (12 + 18 + 24 + 30) / 4, atol=0.01)
        assert np.isclose(ds["tp"][0, 0, 0], 4.0)                 # 4 x 1 kg m-2
        assert np.isclose(ds["ssrd"][0, 0, 0], 4 * 6.0e5, rtol=1e-3)
        assert np.isclose(ds["si10"][0, 0, 0], 5.0, rtol=1e-3)
        assert np.isclose(ds["wdir10"][0, 0, 0], DV.direction(3.0, 4.0), atol=0.1)
        assert np.isclose(ds["sd"][0, 0, 0], 20.0)
        assert ds["sd"].comment.startswith("20CRv3 stream joins")
        assert ds.title.startswith("20CRv3 (ensemble mean) daily surface")
        assert "fg10" not in ds.variables

    # 0000: 31 Jan needs 1 Feb 00 from the February file
    with netCDF4.Dataset(D.daily_path(root, "20crv3", "0000", "sfc", 1836, 1)) as ds:
        days = to_datetime64(ds["time"][:], ds["time"].units)
        assert days[-1] == np.datetime64("1836-01-31")
        assert days[0] == np.datetime64("1836-01-02")             # 1 Jan: t2m missing at 00 UTC
    with netCDF4.Dataset(D.daily_path(root, "20crv3", "1818", "pl", 1836, 2)) as ds:
        assert list(ds["pressure_level"][:]) == daily.LEVELS_HPA
        assert np.allclose(ds["z"][3, :, 2, 2], daily.LEVELS_HPA)
        r = DV.rh_from_q(np.float32(0.005), np.float32(270.0), daily.LEVELS_HPA[3] * 100.0)
        assert np.isclose(ds["r"][3, 3, 0, 0], r, rtol=1e-3)
        assert ds["w"].units == "Pa s-1"
        assert ds["time"].size == 29
    miss = D.missing_path(root, 1836, 1)
    assert os.path.exists(miss) and "1836-01-01" in open(miss).read()


def test_skip_existing(archive, capsys):
    assert daily.main(["--year", "1836", "--months", "2", "--kinds", "sfc", "--archive-root", archive]) == 0
    assert "all files exist" in capsys.readouterr().out


def test_failure_reported(tmp_path, archive, capsys):
    assert daily.main(["--year", "1836", "--months", "5", "--kinds", "sfc",
                       "--archive-root", archive, "--out", str(tmp_path / "d")]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_refuses_tmp(monkeypatch):
    monkeypatch.undo()
    assert daily.main(["--year", "1836", "--archive-root", "/tmp/x"]) == 2
