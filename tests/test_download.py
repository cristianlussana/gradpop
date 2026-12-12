"""Tests of the production downloader with synthetic yearly PSL-like files.

The network is replaced: HEAD and download read local files laid out like
PSL's folders. Grid: global 5° (lat 90 -> 25, lon 0..355), so the bigeu
edges 85N, 30N, 30W (=330), 65E are grid points (box 12 x 20).
"""
import json
import os
import shutil

import numpy as np
import netCDF4
import pytest

from gradpop import paths
from gradpop.c20crv3 import catalog, check, download, psl
from gradpop.timeaxis import from_datetime64, to_datetime64

PSL_UNITS = "hours since 1800-1-1 00:00:0.0"
LAT = np.arange(90, 24.9, -5.0)
LON = np.arange(0, 360, 5.0)
LEV28 = [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450,
         400, 350, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10, 5, 1]
YEAR = 1950


def year_times(year, drop_last=False):
    t0 = np.datetime64(f"{year}-01-01T00:00:00", "s")
    t1 = np.datetime64(f"{year + 1}-01-01T00:00:00", "s")
    t = np.arange(t0, t1, np.timedelta64(3 * 3600, "s"))
    return t[:-1] if drop_last else t


def write_year(path, var, times, levels=None, long_name="", with_time=True, sea_missing=False):
    """value = time index + lat/1000 (+ level/1e6): lets tests check positions.
    sea_missing: points with lon < 30 (a 'sea' strip) get PSL's missing value."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        if with_time:
            ds.createDimension("time", None)
        if levels is not None:
            ds.createDimension("level", len(levels))
        ds.createDimension("lat", LAT.size)
        ds.createDimension("lon", LON.size)
        if with_time:
            t = ds.createVariable("time", "f8", ("time",))
            t.units = PSL_UNITS
            t.coordinate_defines = "start"
            t[:] = from_datetime64(times, PSL_UNITS)
        if levels is not None:
            ds.createVariable("level", "f4", ("level",))[:] = levels
        ds.createVariable("lat", "f4", ("lat",))[:] = LAT
        ds.createVariable("lon", "f4", ("lon",))[:] = LON
        dims = (("time",) if with_time else ()) + (("level",) if levels is not None else ()) + ("lat", "lon")
        v = ds.createVariable(var, "f4", dims, fill_value=np.float32(-9.96921e36))
        v.long_name = long_name or f"synthetic {var}"
        v.units = "x"
        nt = times.size if with_time else 1
        base = np.arange(nt, dtype=np.float32)[:, None, None] + (LAT / 1000.0).astype(np.float32)[None, :, None]
        base = np.broadcast_to(base, (nt, LAT.size, LON.size))
        if levels is not None:
            data = base[:, None] + (np.asarray(levels, np.float32) / 1e6)[None, :, None, None]
        else:
            data = base
        data = np.array(data if with_time else data[0], dtype=np.float32)
        if sea_missing:
            data[..., LON < 30] = np.float32(-9.96921e36)
        v[:] = data


@pytest.fixture(scope="session")
def psl_tree(tmp_path_factory):
    """A small PSL-like tree for 1950 (SI) with the variables the tests use."""
    root = tmp_path_factory.mktemp("psl")
    t = year_times(YEAR)
    write_year(root / "2mSI/air.2m.1950.nc", "air", t)
    write_year(root / "2mSI/tmax.2m.1950.nc", "tmax", t, long_name="3-hourly Maximum temperature at 2 m")
    write_year(root / "accumsSI/apcp.1950.nc", "apcp", t,
               long_name="3-hourly accumulated total precipitation at surface")
    write_year(root / "sfcSI/prmsl.1950.nc", "prmsl", t)                  # not in miscSI
    write_year(root / "miscSI/tcdc.eatm.1950.nc", "tcdc", t,
               long_name="3-hourly average total cloud cover")             # kind mismatch
    write_year(root / "prsSI/air.1950.nc", "air", t, levels=[1000, 975, 950, 925, 900, 850, 800, 700, 500, 300])
    write_year(root / "sfcSI/skt.1950.nc", "skt", year_times(YEAR, drop_last=True))  # 1 step short
    write_year(root / "sfcSI/snowc.1950.nc", "snowc", t, sea_missing=True)   # land-only field
    write_year(root / "sfcSI/hpbl.1950.nc", "hpbl", t, sea_missing=True)     # unexpected gaps
    write_year(root / "timeInvariantSI/hgt.sfc.nc", "hgt", t[:1])          # constant with 1 time step
    write_year(root / "timeInvariantSI/land.nc", "land", t, with_time=False)  # constant, no time
    return root


@pytest.fixture
def net(psl_tree, monkeypatch, tmp_path):
    """Replace HEAD, download and OPeNDAP by local files; return archive/scratch roots."""
    def local(url):
        for base in (psl.HTTPS_BASE + "/", f"{psl.THREDDS}/dodsC/{psl.DATASET_PATH}/"):
            if url.startswith(base):
                return str(psl_tree / url[len(base):])
        raise AssertionError(url)

    def fake_head(url, **kw):
        p = local(url)
        return (True, os.path.getsize(p)) if os.path.exists(p) else (False, None)

    def fake_fetch(url, dest, **kw):
        shutil.copy(local(url), dest)
        return os.path.getsize(dest), 0.5

    monkeypatch.setattr(download, "head", fake_head)
    monkeypatch.setattr(psl, "fetch", fake_fetch)
    monkeypatch.setattr(download, "opendap_url", lambda rel: str(psl_tree / rel))
    monkeypatch.setattr(paths, "is_tmp", lambda p: False)
    arch, scr = tmp_path / "archive", tmp_path / "scratch"
    return dict(archive=str(arch), scratch=str(scr), psl=psl_tree,
                args=["--archive-root", str(arch), "--scratch", str(scr), "--no-log-file"])


def run(net, extra, capsys):
    code = download.main(extra + net["args"])
    return code, capsys.readouterr().out


def times_of(path):
    with netCDF4.Dataset(path) as ds:
        t = to_datetime64(ds["time"][:], ds["time"].units)
        b = to_datetime64(ds["time_bnds"][:], ds["time_bnds"].units) if "time_bnds" in ds.variables else None
        return t, b


def test_year_end_to_end(net, capsys):
    code, out = run(net, ["--year", "1950", "--kinds", "sfc", "plev",
                          "--vars", "air2m", "tmax2m", "apcp", "prmsl", "air"], capsys)
    assert code == 0, out
    assert "done 5, skipped 0, failed 0" in out
    a = net["archive"]
    for key, kd in (("air2m", "sfc"), ("tmax2m", "sfc"), ("apcp", "sfc"), ("prmsl", "sfc"), ("air", "plev")):
        for m in range(1, 13):
            assert os.path.exists(f"{a}/nc/{kd}/{key}/1950/20crv3_{kd}_{key}_1950{m:02d}.nc")
        marker = json.load(open(f"{a}/done/{kd}/1950/{key}.done"))
        assert len(marker["months"]) == 12
    # interval field: end-labelled, times kept, bounds (T-3h, T]
    t, b = times_of(f"{a}/nc/sfc/apcp/1950/20crv3_sfc_apcp_195002.nc")
    assert str(t[0]) == "1950-02-01T00:00:00" and str(t[-1]) == "1950-02-28T21:00:00"
    assert str(b[0, 0]) == "1950-01-31T21:00:00"
    # values: Feb 1 00 UTC is index 31*8 in the year
    with netCDF4.Dataset(f"{a}/nc/sfc/apcp/1950/20crv3_sfc_apcp_195002.nc") as ds:
        assert ds["apcp"].shape == (224, 12, 20)
        assert np.isclose(ds["apcp"][0, 0, 0], 248 + 0.085)
        assert ds["latitude"][0] == 85 and ds["longitude"][0] == -30 and ds["longitude"][-1] == 65
        assert ds.stream == "SI" and ds.production_stream == "1946-1950"
        assert ds.psl_file == "accumsSI/apcp.1950.nc"
    # instantaneous: no bounds
    t, b = times_of(f"{a}/nc/sfc/air2m/1950/20crv3_sfc_air2m_195001.nc")
    assert b is None and str(t[0]) == "1950-01-01T00:00:00"
    # pressure levels: 9 levels in our order
    with netCDF4.Dataset(f"{a}/nc/plev/air/1950/20crv3_plev_air_195001.nc") as ds:
        assert list(ds["level"][:]) == [1000, 975, 950, 925, 900, 850, 700, 500, 300]
        assert ds["air"].shape == (248, 9, 12, 20)
    # prmsl found in the second candidate folder
    assert json.load(open(f"{a}/done/sfc/1950/prmsl.done"))["psl_file"] == "sfcSI/prmsl.1950.nc"
    # downloads removed, scratch job dir removed
    assert not os.path.exists(net["scratch"]) or os.listdir(net["scratch"]) == []


def test_rerun_skips_and_force_redoes(net, capsys):
    run(net, ["--year", "1950", "--vars", "air2m"], capsys)
    code, out = run(net, ["--year", "1950", "--vars", "air2m"], capsys)
    assert code == 0 and "done already, skipped" in out and "done 0, skipped 1" in out
    code, out = run(net, ["--year", "1950", "--vars", "air2m", "--force"], capsys)
    assert code == 0 and "done 1, skipped 0" in out


def test_failures_do_not_stop_the_year(net, capsys):
    # skt has one time step too few; air2m must still be done
    code, out = run(net, ["--year", "1950", "--vars", "skt", "air2m"], capsys)
    assert code == 1
    assert "done 1, skipped 0, failed 1" in out
    assert "2919 time steps, expected 2920" in out
    assert not os.path.exists(f"{net['archive']}/done/sfc/1950/skt.done")
    assert not os.path.exists(f"{net['archive']}/nc/sfc/skt")
    assert "exit code 1" in out


def test_missing_file_reported(net, capsys):
    code, out = run(net, ["--year", "1950", "--vars", "pres"], capsys)
    assert code == 1 and "none of ['sfcSI/pres.sfc.1950.nc'] exists" in out


def test_size_mismatch(net, capsys, monkeypatch):
    real = download.head
    monkeypatch.setattr(download, "head", lambda url, **kw: (True, real(url)[1] + 1))
    code, out = run(net, ["--year", "1950", "--vars", "air2m"], capsys)
    assert code == 1 and "server said" in out


def test_not_enough_scratch(net, capsys, monkeypatch):
    class Usage:
        free = 10
    monkeypatch.setattr(download.shutil, "disk_usage", lambda p: Usage())
    code, out = run(net, ["--year", "1950", "--vars", "air2m"], capsys)
    assert code == 1 and "not enough space" in out


def test_kind_mismatch_warns(net, capsys):
    code, out = run(net, ["--year", "1950", "--vars", "tcdc"], capsys)
    assert code == 0
    assert "catalog kind 'inst' but long_name says 'mean'" in out


def test_constants(net, capsys):
    code, out = run(net, ["--task", "1", "--kinds", "const"], capsys)
    assert code == 0, out
    a = net["archive"]
    for key in ("hgt_sfc", "land"):
        p = f"{a}/nc/const/20crv3_const_{key}.nc"
        with netCDF4.Dataset(p) as ds:
            assert "time" not in ds.dimensions
            assert ds[key].shape == (12, 20)
        assert os.path.exists(f"{a}/done/const/{key}.done")


def test_dry_run(net, capsys):
    code, out = run(net, ["--year", "1950", "--vars", "apcp", "tcdc", "air", "--kinds", "sfc", "plev",
                          "--dry-run"], capsys)
    assert code == 0, out
    assert "accumsSI/apcp.1950.nc" in out and "var=apcp" in out
    assert "long_name suggests mean" in out
    assert "total size of the 3 PSL files" in out
    assert not os.path.exists(os.path.join(net["archive"], "nc"))


def test_dry_run_missing_level(net, capsys, monkeypatch):
    monkeypatch.setattr(catalog, "PLEVV", catalog.PLEVV)  # unchanged; use a level not in the file
    v = catalog.BY_KEY["air"]
    monkeypatch.setattr(type(v), "levels", property(lambda self: [1000, 123]))
    code, out = run(net, ["--year", "1950", "--vars", "air", "--kinds", "plev", "--dry-run"], capsys)
    assert code == 1 and "levels [123] not in file" in out


def test_print_year(capsys):
    assert download.main(["--task", "77", "--print-year"]) == 0
    assert capsys.readouterr().out.strip() == "1939"


def test_refuses_tmp(capsys):
    assert download.main(["--year", "1950", "--archive-root", "/tmp/x"]) == 2
    assert "never write to /tmp" in capsys.readouterr().err


def test_check_lists_and_resubmits(net, capsys):
    run(net, ["--year", "1950", "--vars", "air2m"], capsys)
    code = check.main(["--archive-root", net["archive"], "--first", "1949", "--last", "1951",
                       "--kinds", "sfc", "--deep"])
    out = capsys.readouterr().out
    assert code == 0
    assert "sfc  :      1 /     63 variable-years done" in out
    assert "1950 (task  11):" in out and "air2m" not in out.split("1950 (task  11):")[1].splitlines()[0]
    assert "1949 (task 180)" not in out          # 1949 is task 10
    assert "qsub -t 10-12 sge/run_20crv3.sh" in out


def test_check_deep_finds_missing_month(net, capsys):
    run(net, ["--year", "1950", "--vars", "air2m"], capsys)
    os.remove(f"{net['archive']}/nc/sfc/air2m/1950/20crv3_sfc_air2m_195003.nc")
    code = check.main(["--archive-root", net["archive"], "--first", "1950", "--last", "1950",
                       "--kinds", "sfc", "--deep"])
    out = capsys.readouterr().out
    assert code == 1 and "air2m 1950: done but" in out


def test_ranges():
    assert check.ranges([1, 2, 3, 7, 9, 10]) == [(1, 3), (7, 7), (9, 10)]
    assert check.ranges([]) == []


def test_land_only_missing_is_expected(net, capsys):
    code, out = run(net, ["--year", "1950", "--vars", "snowc"], capsys)
    assert code == 0, out
    assert "WARNING" not in out
    # box lon -30..65 at 5 deg: points with source lon 0, 5, ..., 25 (6 of 20) are 'sea'
    assert "missing values over open sea (expected, land/sea-ice only): 16128..17856 per month" in out
    with netCDF4.Dataset(f"{net['archive']}/nc/sfc/snowc/1950/20crv3_sfc_snowc_195001.nc") as ds:
        assert "land / sea-ice only" in ds.missing_values
        ds.set_auto_mask(False)
        assert np.isnan(ds["snowc"][0]).sum() == 12 * 6
    marker = json.load(open(f"{net['archive']}/done/sfc/1950/snowc.done"))
    assert marker["months"]["195001"]["missing"] == 248 * 12 * 6


def test_other_missing_still_warns(net, capsys):
    code, out = run(net, ["--year", "1950", "--vars", "hpbl"], capsys)
    assert code == 0
    assert "WARNING: sfc/hpbl 1950-01: 17856 missing values" in out
    with netCDF4.Dataset(f"{net['archive']}/nc/sfc/hpbl/1950/20crv3_sfc_hpbl_195001.nc") as ds:
        assert "missing_values" not in ds.ncattrs()
