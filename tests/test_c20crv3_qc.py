"""20CRv3 archive QC (gradpop.c20crv3.qc) on a small synthetic archive."""
import json
import os

import netCDF4
import numpy as np
import pytest

from gradpop import paths
from gradpop.c20crv3 import catalog, qc
from gradpop.c20crv3.download import const_path, done_path, month_path
from gradpop.ncio import write_box
from gradpop.timeaxis import month_bounds

Y0, Y1 = 1836, 1846                     # joins 1841, 1846
LAT = np.arange(85.0, 29.0, -5.0)       # coarse grid is enough for the logic
LON = np.arange(-30.0, 66.0, 5.0)
JUMP = 10.0                             # air2m offset for the whole of 1841


def _land():
    la, lo = np.meshgrid(LAT, LON, indexing="ij")
    return ((lo >= 5) & (lo <= 20)).astype(np.float32)   # a land strip through Norway


def _times(y, m):
    t0, t1 = month_bounds(y, m)
    step = np.timedelta64(12 * 3600, "s")
    return np.arange(t0 + step, t1 + step, step)          # end-labelled-like stamps


def _write_month(root, v, y, m, rng, level_vals=None):
    t = _times(y, m)
    shape = (t.size, LAT.size, LON.size)
    if v.key == "air2m":
        base = 270.0 + (JUMP if y == 1841 else 0.0)
        data = base + rng.normal(0, 0.3, shape)
    elif v.key == "snowc":
        data = np.full(shape, 50.0)
        data[:, _land() < 0.5] = np.nan
        if (y, m) == (1838, 3):
            data[0, 4, 9] = 150.0                       # outside 0..100
    else:                                               # plev air: (t, lev, lat, lon)
        data = 250.0 + rng.normal(0, 0.3, (t.size, len(level_vals), LAT.size, LON.size))
    res = dict(data=data.astype(np.float32), times=t, lat=LAT, lon=LON,
               levels=level_vals, attrs={})
    out = month_path(root, v, y, m)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_box(out, res, v.key, "inst")


_REAL_IS_TMP = paths.is_tmp


@pytest.fixture(autouse=True)
def allow_pytest_tmp(monkeypatch):
    """pytest's temp folder is on Lustre on PPI but may be /tmp elsewhere."""
    monkeypatch.setattr(paths, "is_tmp", lambda p: False)


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("qc_archive"))
    rng = np.random.default_rng(1)
    land = catalog.BY_KEY["land"]
    os.makedirs(os.path.dirname(const_path(root, land)), exist_ok=True)
    write_box(const_path(root, land), dict(data=_land(), times=None, lat=LAT, lon=LON,
                                           levels=None, attrs={}), "land", "inst")
    for y in range(Y0, Y1 + 1):
        for m in range(1, 13):
            _write_month(root, catalog.BY_KEY["air2m"], y, m, rng)
            _write_month(root, catalog.BY_KEY["snowc"], y, m, rng)
            _write_month(root, catalog.BY_KEY["air"], y, m, rng, level_vals=[850.0, 500.0])
    return root


@pytest.fixture
def few_series(monkeypatch):
    sub = [("air2m", catalog.BY_KEY["air2m"], None), ("snowc", catalog.BY_KEY["snowc"], None),
           ("air_850", catalog.BY_KEY["air"], 850), ("air_500", catalog.BY_KEY["air"], 500)]
    monkeypatch.setattr(qc, "series_list", lambda: sub)
    return sub


# --- helpers -----------------------------------------------------------------
def test_series_list_and_keys():
    s = qc.series_list()
    assert len(s) == len(catalog.SFC) + 2 * len(catalog.PLEVV) == 33
    assert qc.series_key("air_850") == "air"
    assert qc.series_key("pr_wtr") == "pr_wtr"
    assert all(qc.series_key(n) in qc.LIMITS for n, _, _ in s)


def test_decades():
    assert qc.N_DECADES == 18
    assert qc.decade_years(1) == (1836, 1845)
    assert qc.decade_years(18) == (2006, 2015)
    with pytest.raises(ValueError):
        qc.decade_years(19)


def test_joins():
    joins = [y for y in range(1836, 2016) if qc.is_join(y)]
    assert joins[0] == 1841 and joins[-1] == 2011 and len(joins) == 35
    assert all(y % 10 in (1, 6) for y in joins)
    assert qc.is_join(qc.STREAM_SWITCH_YEAR)


def test_robust_z():
    ref = np.array([0.0, 1, -1, 0.5, -0.5])
    z = qc.robust_z([0.0, 20.0], ref)
    assert abs(z[0]) < 1e-9 and z[1] > 4
    z = qc.robust_z([3.0, 3.0, 4.0], [3.0, 3.0, 3.0])     # MAD 0
    assert z[0] == 0 and np.isinf(z[2])


def test_region_masks():
    mk = qc.region_masks(LAT, LON, _land())
    assert mk["box"].all()
    assert 0 < mk["norway_land"].sum() < mk["norway"].sum() < mk["box"].sum()


# --- part B + merge ---------------------------------------------------------
def test_part_and_merge(archive, few_series, capsys):
    assert qc.main(["--archive-root", archive, "part", "--years", "1836", "1840"]) == 0
    assert qc.main(["--archive-root", archive, "part", "--years", "1841", "1846"]) == 0
    assert qc.main(["--archive-root", archive, "merge"]) == 0
    out = capsys.readouterr().out

    p = os.path.join(archive, "qc", "qc_20crv3_summary.nc")
    with netCDF4.Dataset(p) as ds:
        names = [str(x) for x in ds["series"][:]]
        years = ds["year"][:].tolist()
        assert years[0] == 1836 and years[-1] == 2015      # full period, unread years empty
        i_air, i_snc = names.index("air2m"), names.index("snowc")
        iy = years.index(1841)
        flag = ds["flag"][:]
        step = ds["step"][:]
        # the 10 K offset of 1841 is flagged at its join, in every region
        assert flag[i_air, :, iy].all()
        assert abs(step[i_air, 0, iy] - JUMP) < 0.5
        # and the step back at 1 Jan 1842 is not a join: never flagged
        assert not flag[:, :, years.index(1842)].any()
        # (no assertion on pure-noise series: with only 8 ordinary New Years here
        #  the MAD is unstable and noise can pass z > 4; the real run has 144)
        # 1846 (an ordinary join) is not flagged for air2m
        assert not flag[i_air, :, years.index(1846)].any()
        # monthly mean of air2m in 1841 includes the jump
        mm = ds["mon_mean"][:]
        assert abs(mm[i_air, 0, iy, 5] - 280.0) < 0.2
        assert abs(mm[i_air, 0, years.index(1840), 5] - 270.0) < 0.2
        # snowc: NaN over sea is counted, Norway land has none, one value out of range
        nan = ds["mon_nan"][:]
        assert nan[i_snc, 0, 0, 0] > 0 and nan[i_snc, 2, 0, 0] == 0
        assert ds["mon_oor"][:][i_snc, 0, years.index(1838), 2] == 1
        assert ds["mon_oor"][:][i_air].sum() == 0
        assert ds["is_join"][:][iy] == 1
    assert os.path.getsize(p) < 5e6
    assert "air2m" in out and "1841" in out
    assert "snowc: 1 values in 1 years" in out
    assert "expected (land-only)" in out
    rep = open(os.path.join(archive, "qc", "qc_report.txt")).read()
    assert "New-Year steps flagged" in rep


def test_part_reports_missing_file(archive, few_series, capsys, tmp_path):
    os.rename(month_path(archive, catalog.BY_KEY["air2m"], 1843, 7), tmp_path / "x.nc")
    try:
        assert qc.main(["--archive-root", archive, "part", "--years", "1843", "1843"]) == 1
        assert "missing monthly files: 1" in capsys.readouterr().out
    finally:
        os.rename(tmp_path / "x.nc", month_path(archive, catalog.BY_KEY["air2m"], 1843, 7))


def test_merge_without_parts(tmp_path, capsys):
    assert qc.main(["--archive-root", str(tmp_path), "merge"]) == 1


# --- part A -----------------------------------------------------------------
def _marker(root, v, y, nbytes, secs, per_step):
    """Done marker with 8 steps per day (leap years have more) and `per_step`
    missing values per time step."""
    import calendar
    p = done_path(root, v, y)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    months = {}
    for m in range(1, 13):
        n = 8 * calendar.monthrange(y, m)[1]
        months[f"{y}{m:02d}"] = dict(missing=int(per_step * n), shape=[n, 56, 96])
    json.dump(dict(bytes=nbytes, download_seconds=secs, total_seconds=secs + 5,
                   months=months), open(p, "w"))


def test_markers(tmp_path, capsys):
    root = str(tmp_path)
    for y in range(1836, 1866):                       # 1836, 1840, ... are leap years
        _marker(root, catalog.BY_KEY["air2m"], y, 100e6 + 1e5 * (y % 3), 10.0, 0)
        _marker(root, catalog.BY_KEY["snowc"], y, 100e6, 10.0, 3053)            # fixed mask
        _marker(root, catalog.BY_KEY["snod"], y, 100e6 + 1e6 * (y - 1836), 10.0,
                2000 + 10 * (y - 1836) + 3 * (y % 2))                            # trend
    _marker(root, catalog.BY_KEY["snowc"], 1866, 100e6, 10.0, 9000)            # unusual gaps
    _marker(root, catalog.BY_KEY["air2m"], 1866, 10e6, 10.0, 0.01)             # small + NaN
    assert qc.main(["--archive-root", root, "markers"]) == 0
    out = capsys.readouterr().out
    assert "variable-years done: 92 /" in out
    assert "sfc/air2m 1866: " in out                            # unexpected missing
    assert "unusual: 1866 9000 per step" in out
    snowc_block = out.split("snowc:")[1].split("\n\n")[0]
    assert snowc_block.count("unusual") == 1                    # leap years not flagged
    snod_block = out.split("snod:")[1].split("snowc:")[0]
    assert "unusual" not in snod_block and "by decade: 1830s" in snod_block   # trend not flagged
    sizes = out.split("file sizes")[1].split("download speed")[0]
    assert "sfc/air2m 1866: 10.0 MB" in sizes and "snod" not in sizes
    assert os.path.exists(os.path.join(root, "qc", "markers.csv"))


def test_neighbour_z():
    x = np.arange(50, dtype=float) * 3 + np.tile([0.0, 0.5], 25)     # trend + wiggle
    assert np.nanmax(np.abs(qc.neighbour_z(x))) < 4
    x[20] += 100
    z = qc.neighbour_z(x)
    assert z[20] > 4 and np.sum(np.abs(z) > 4) == 1
    assert np.all(qc.neighbour_z(np.full(10, 7.0)) == 0)


def test_tcdc_packing_limit():
    assert qc.LIMITS["tcdc"] == (0, 100.5)


def test_jumps(archive, capsys):
    assert qc.main(["--archive-root", archive, "jumps", "--series", "air2m",
                    "--first", "1837", "--last", "1846"]) == 0
    out = capsys.readouterr().out
    line = [l for l in out.splitlines() if l.strip().startswith("1841:")][0]
    assert "100.0 %" in line                                    # the whole box jumps
    with netCDF4.Dataset(os.path.join(archive, "qc", "jumps_air2m.nc")) as ds:
        yrs = ds["year"][:].tolist()
        st = ds["step"][:]
        assert yrs == list(range(1837, 1847))
        assert st.shape == (10, LAT.size, LON.size)
        assert abs(np.mean(st[yrs.index(1841)]) - JUMP) < 0.3
        assert abs(np.mean(st[yrs.index(1842)]) + JUMP) < 0.3
        assert ds["is_join"][:][yrs.index(1846)] == 1


def test_jumps_unknown_series(archive):
    with pytest.raises(SystemExit):
        qc.main(["--archive-root", archive, "jumps", "--series", "nope"])


def test_refuses_tmp(monkeypatch):
    monkeypatch.setattr(paths, "is_tmp", _REAL_IS_TMP)
    assert qc.main(["--archive-root", "/tmp/x", "merge"]) == 2
