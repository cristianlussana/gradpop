"""ERA5 daily products: synthetic 6-hourly archive -> daily files (NORA3 conventions)."""
import datetime as dt
import os

import numpy as np
import pytest

from gradpop.era5 import daily as cli
from gradpop.era5 import products as P
from gradpop.post import daily as D
from gradpop.post import derive as DV
from gradpop.post import rules as R

netCDF4 = pytest.importorskip("netCDF4")
pytest.importorskip("xarray")

from era5_synth import (LAT, LON, PL6H, SFC6H, sixh_value, write_6h_month,  # noqa: E402
                        write_const, write_plev_month)


def _archive(root, months):
    write_const(root)
    for y, m in months:
        write_6h_month(root, y, m)
        write_plev_month(root, y, m)


def _read(path, var):
    with netCDF4.Dataset(path) as ds:
        return np.ma.filled(ds[var][:], np.nan), ds


def _stamp_values(var, defn, day, lev=None):
    return [sixh_value(var, t, lev) for t in R.stamps(defn, day)]


def test_product_variables():
    names = [v.name for v in P.SFC]
    assert names[:4] == ["t2m", "mx2t", "mn2t", "fg10"]
    for n in ("q2m", "si10", "wdir10", "cp", "ro", "rsn"):
        assert n in names
    for n in ("lsp", "d2m", "es", "w"):
        assert n not in names and n not in [v.name for v in P.PL]
    units = {v.name: v.units for v in P.VARIABLES}
    for n in ("tp", "sf", "e", "sd", "tcwv"):
        assert units[n] == "kg m-2"
    assert [v.name for v in P.PL] == ["z", "t", "q", "r", "u", "v", "cc"]
    assert P.LEVELS_HPA == [300, 500, 700, 850, 900, 925, 950, 1000]
    bits = {v.name: v.keepbits for v in P.VARIABLES}
    assert bits["t2m"] == 14 and bits["msl"] == 16 and bits["tp"] == 12 and bits["z"] == 14
    assert P.task_month(1) == (1940, 1) and P.task_month(1043) == (2026, 11)
    assert P.month_task(2026, 11) == 1043


def test_daily_month(tmp_path):
    root, out = str(tmp_path / "arch"), str(tmp_path / "daily")
    _archive(root, [(1950, 1), (1950, 2), (1950, 3)])
    prod = P.product(root)
    w = D.run_month(prod, out, 1950, 2, log=lambda *a: None)
    assert w == {(d, k): 28 for d in ("0606", "1818", "0000") for k in ("sfc", "pl")}
    assert not any(f.endswith(".part") for _, _, fs in os.walk(out) for f in fs)

    day = dt.date(1950, 2, 10)
    j = day.day - 1
    f = D.daily_path(out, "era5", "0606", "sfc", 1950, 2)
    assert f.endswith("daily/0606/sfc/1950/era5_daily_0606_sfc_195002.nc")
    with netCDF4.Dataset(f) as ds:
        t = ds["time"]
        assert t.units == "hours since 1900-01-01 00:00:00" and t.dtype == np.float64
        assert netCDF4.num2date(t[j], t.units, t.calendar).strftime("%Y-%m-%d %H") == "1950-02-10 00"
        b = netCDF4.num2date(ds["time_bnds"][j], t.units, t.calendar)
        assert [x.strftime("%Y-%m-%d %H") for x in b] == ["1950-02-09 06", "1950-02-10 06"]
        assert ds.dimensions["latitude"].size == 3 and ds["latitude"][0] == LAT[0]
        tp = ds["tp"]
        assert tp.units == "kg m-2" and tp.aggregation_rule == "sum"
        assert tp.precision_kept_mantissa_bits == 12
        assert float(tp._FillValue) == pytest.approx(9.96921e36, rel=1e-6)
        assert tp.chunking() == [1, 3, 4] and tp.filters()["complevel"] == 4
        s = _stamp_values("tp", "0606", day)
        np.testing.assert_allclose(tp[j][0, 0], 1000 * (s[1] + s[2] + s[3] + s[4]), rtol=1e-3)
        s = _stamp_values("t2m", "0606", day)
        np.testing.assert_allclose(ds["t2m"][j][0, 0], np.mean(s[1:]), rtol=1e-4)
        s = _stamp_values("msl", "0606", day)
        np.testing.assert_allclose(ds["msl"][j][0, 0], (s[0] / 2 + sum(s[1:4]) + s[4] / 2) / 4,
                                   rtol=1e-4)
        s = _stamp_values("mx2t", "0606", day)
        np.testing.assert_allclose(ds["mx2t"][j][0, 0], max(s[1:]), rtol=1e-4)
        td, sp = _stamp_values("d2m", "0606", day), _stamp_values("sp", "0606", day)
        q = [float(DV.q_from_dewpoint(a, b)) for a, b in zip(td, sp)]
        np.testing.assert_allclose(ds["q2m"][j][0, 0], (q[0] / 2 + sum(q[1:4]) + q[4] / 2) / 4,
                                   rtol=1e-3)
        u, v = _stamp_values("u10", "0606", day), _stamp_values("v10", "0606", day)
        trap = lambda x: (x[0] / 2 + sum(x[1:4]) + x[4] / 2) / 4          # noqa: E731
        sp10 = [float(np.hypot(a, b)) for a, b in zip(u, v)]
        np.testing.assert_allclose(ds["si10"][j][0, 0], trap(sp10), rtol=1e-3)
        # direction of the daily mean wind (from trapezoidal u10, v10), not a mean of angles
        np.testing.assert_allclose(ds["wdir10"][j][0, 0],
                                   float(DV.direction(trap(u), trap(v))), atol=0.1)
        for name in [v.name for v in P.SFC]:
            assert np.isfinite(ds[name][:]).all(), name
        assert ds.day_definition.startswith("0606:") and "kg m-2" in ds.units_note

    f = D.daily_path(out, "era5", "1818", "pl", 1950, 2)
    with netCDF4.Dataset(f) as ds:
        assert list(ds["pressure_level"][:]) == P.LEVELS_HPA
        assert ds["t"].dimensions == ("time", "pressure_level", "latitude", "longitude")
        k = P.LEVELS_HPA.index(850)
        s = _stamp_values("t", "1818", day, 850)
        np.testing.assert_allclose(ds["t"][j][k, 0, 0], (s[0] / 2 + sum(s[1:4]) + s[4] / 2) / 4,
                                   rtol=1e-4)
        qq, tt = _stamp_values("q", "1818", day, 850), _stamp_values("t", "1818", day, 850)
        r = [float(DV.rh_from_q(a, b, 85000.0)) for a, b in zip(qq, tt)]
        np.testing.assert_allclose(ds["r"][j][k, 0, 0], (r[0] / 2 + sum(r[1:4]) + r[4] / 2) / 4,
                                   rtol=1e-3)
        for name in [v.name for v in P.PL]:
            assert np.isfinite(ds[name][:]).all(), name


def test_incomplete_days_and_skip(tmp_path):
    root, out = str(tmp_path / "arch"), str(tmp_path / "daily")
    _archive(root, [(1950, 2)])                   # no January, no March
    prod = P.product(root)
    w = D.run_month(prod, out, 1950, 2, defs=("0606", "1818", "0000"), log=lambda *a: None)
    # sfc (6-hourly periods, end-labelled): 1 Feb 00 UTC is the period ending then, so it
    # is in the JANUARY file; 1 Mar 00 UTC is in the February file.
    # pl (instantaneous): 1 Feb 00 UTC is in February, 1 Mar 00 UTC in March.
    assert w[("0606", "sfc")] == 27 and w[("1818", "sfc")] == 27 and w[("0000", "sfc")] == 27
    assert w[("0606", "pl")] == 27 and w[("1818", "pl")] == 27 and w[("0000", "pl")] == 27
    with netCDF4.Dataset(D.daily_path(out, "era5", "0606", "sfc", 1950, 2)) as ds:
        t = ds["time"]
        first = netCDF4.num2date(t[0], t.units, t.calendar)
        assert first.strftime("%Y-%m-%d") == "1950-02-02"
    miss = open(D.missing_path(out, 1950, 2)).read()
    assert "0606 sfc 1950-02-01 missing stamps 1950-01-31T06" in miss
    assert "0000 pl 1950-02-28 missing stamps 1950-03-01T00" in miss
    assert "0000 sfc 1950-02-01 missing stamps 1950-02-01T00" in miss
    # existing files are skipped; overwrite rewrites
    assert D.run_month(prod, out, 1950, 2, log=lambda *a: None) == {}
    assert len(D.run_month(prod, out, 1950, 2, defs=("0000",), kinds=("sfc",), overwrite=True,
                           log=lambda *a: None)) == 1


def test_nan_stamp_values_make_day_incomplete(tmp_path):
    """A stamp whose reference values are all NaN (e.g. 2026-12-01 00 UTC before December
    is downloaded) counts as missing; the day is not written."""
    import xarray as xr
    root, out = str(tmp_path / "arch"), str(tmp_path / "daily")
    _archive(root, [(1950, 1), (1950, 2)])
    f = P.sixh_path(root, "sfc", "t2m", 1950, 2)
    ds = xr.load_dataset(f)
    ds["t2m"][-1] = np.nan
    ds.to_netcdf(f + ".new")
    os.replace(f + ".new", f)
    w = D.run_month(P.product(root), out, 1950, 2, defs=("0000",), kinds=("sfc",),
                    log=lambda *a: None)
    assert w[("0000", "sfc")] == 27


def test_cli(tmp_path, capsys, monkeypatch):
    assert cli.main(["--task", "961", "--print-task"]) == 0
    assert capsys.readouterr().out.strip() == "2020-01"
    with pytest.raises(SystemExit):
        cli.main(["--month", "2020-01", "--out", "/tmp/x", "--root", str(tmp_path)])
    # pytest's own temp folder may be under /tmp outside PPI: allow it here
    monkeypatch.setattr(cli.paths, "is_tmp", lambda p: False)
    root = str(tmp_path / "arch")
    _archive(root, [(1950, 1), (1950, 2)])
    assert cli.main(["--month", "1950-02", "--root", root, "--defs", "0606",
                     "--kinds", "sfc"]) == 0
    assert os.path.exists(os.path.join(root, "daily", "0606", "sfc", "1950",
                                       "era5_daily_0606_sfc_195002.nc"))
    assert cli.main(["--month", "1950-05", "--root", root]) == 1          # no source files
