"""gradpop.era5: catalog, layout, CDS request, GRIB -> NetCDF, downloader, check.

GRIB tests need cfgrib + eccodes (the era5 venv); they are skipped elsewhere.
No network: the CDS download is replaced by a function writing synthetic GRIB.
"""
import datetime as dt
import os

import numpy as np
import pytest

from gradpop import paths
from gradpop.era5 import archive, catalog, cds, check, download

try:
    import cfgrib  # noqa: F401
    import eccodes  # noqa: F401
    HAVE_GRIB = True
except Exception:          # pragma: no cover
    HAVE_GRIB = False
needs_grib = pytest.mark.skipif(not HAVE_GRIB, reason="cfgrib/eccodes not installed")

ARCH = "/lustre/storeB/project/metkl/senorge2/archive/era5/original_bigeu"


# --------------------------------------------------------------------------- #
# catalog and layout (no GRIB needed)
# --------------------------------------------------------------------------- #
def test_catalog_as_archive():
    assert len(catalog.SFC) == 21 and len(catalog.PLEV) == 7
    assert catalog.short_names("plev") == ["z", "t", "q", "u", "v", "w", "cc"]
    assert catalog.PLEV_LEVELS == ["300", "500", "700", "850", "900", "925", "950", "1000"]
    assert "total_evaporation" in catalog.cds_names("sfc")
    assert "evaporation" not in catalog.cds_names("sfc")
    assert "fg10" in catalog.short_names("sfc") and "i10fg" not in catalog.short_names("sfc")
    assert catalog.TIMES["plev"] == ["00:00", "06:00", "12:00", "18:00"]
    assert len(catalog.TIMES["sfc"]) == 24


def test_tasks_as_archive_run():
    assert catalog.task(1) == catalog.Task("sfc", 1940, 1942)
    assert catalog.task(16) == catalog.Task("sfc", 1985, 1987)
    assert catalog.task(29) == catalog.Task("sfc", 2024, 2026)
    assert catalog.task(30) == catalog.Task("plev", 1940, 1942)
    assert catalog.task(58) == catalog.Task("plev", 2024, 2026)
    for n in range(1, 59):
        t = catalog.task(n)
        assert catalog.task_of(t.kind, t.first_year) == n
        assert catalog.task_of(t.kind, t.last_year) == n
    with pytest.raises(ValueError):
        catalog.task(59)


def test_layout_names_unchanged():
    assert archive.nc_path(ARCH, "sfc", "t2m", 1940, 1) == \
        f"{ARCH}/nc/sfc/t2m/1940/era5_sfc_t2m_194001.nc"
    assert archive.nc_path(ARCH, "plev", "q", 2003, 11) == \
        f"{ARCH}/nc/plev/q/2003/era5_plev_q_200311.nc"
    assert archive.nc_path(ARCH, "const", "lsm", 0, 0) == f"{ARCH}/nc/const/era5_const_lsm.nc"
    assert archive.done_path(ARCH, "plev", 1972, 6) == \
        f"{ARCH}/done/plev/1972/era5_plev_197206.done"
    assert archive.done_path(ARCH, "const", 0, 0) == f"{ARCH}/done/const/era5_const_const.done"
    assert archive.grib_path(ARCH, "sfc", 1989, 9) == f"{ARCH}/grib/sfc/era5_sfc_198909.grib"
    assert paths.ERA5_ARCHIVE == ARCH


def test_request():
    r = cds.request("sfc", 1944, 2)
    assert r["area"] == [85.0, -30.0, 30.0, 65.0]
    assert len(r["day"]) == 29 and len(r["time"]) == 24 and len(r["variable"]) == 21
    assert r["data_format"] == "grib" and "pressure_level" not in r
    r = cds.request("plev", 2025, 6)
    assert r["pressure_level"] == catalog.PLEV_LEVELS and len(r["day"]) == 30
    r = cds.request("const", 2000, 5)
    assert (r["year"], r["month"], r["day"], r["time"]) == (["1940"], ["01"], ["01"], ["00:00"])


def test_months_todo_era5t_lag():
    todo, skipped = download.months_todo([2026, 2026], range(1, 13), today=dt.date(2026, 12, 18))
    assert todo[-1] == (2026, 11) and skipped == [(2026, 12)]
    todo, skipped = download.months_todo([2026, 2026], [11], today=dt.date(2026, 12, 5))
    assert todo == [] and skipped == [(2026, 11)]     # Nov ended 5 days ago < 6


def test_check_ranges_and_format():
    assert check._ranges([16, 17, 18, 26, 31, 32]) == [(16, 18), (26, 26), (31, 32)]
    lines = check.format_missing([(1987, m) for m in range(1, 13)] + [(2016, 4)])
    assert lines == ["1987: all", "2016: 04"]


def test_cli_refuses_tmp_and_area_on_archive(monkeypatch):
    with pytest.raises(SystemExit):
        download.main(["--kind", "sfc", "--years", "2020", "2020", "--outdir", "/tmp/x"])
    monkeypatch.setenv("GRADPOP_ERA5_ARCHIVE", "/lustre/somewhere/era5")
    with pytest.raises(SystemExit):
        download.main(["--kind", "sfc", "--years", "2020", "2020",
                       "--outdir", "/lustre/somewhere/era5", "--area", "61", "10", "59", "12"])


# --------------------------------------------------------------------------- #
# GRIB -> NetCDF
# --------------------------------------------------------------------------- #
def _hours(t):
    return (np.asarray(t, dtype="datetime64[s]") - np.datetime64("1940-01-01T00:00:00")) \
        .astype("int64") / 3600.0


@needs_grib
def test_convert_sfc_month(tmp_path):
    import netCDF4
    import xarray as xr
    from era5_synth import write_month
    root = str(tmp_path)
    g = archive.grib_path(root, "sfc", 1950, 2)
    os.makedirs(os.path.dirname(g))
    write_month(g, "sfc", 1950, 2, ["t2m", "tp"])
    w = cds.convert(g, root, "sfc", 1950, 2, nvars=2)
    assert sorted(w) == ["t2m(672)", "tp(672)"]
    for var, off in (("t2m", 0.0), ("tp", 1000.0)):
        f = archive.nc_path(root, "sfc", var, 1950, 2)
        ds = xr.open_dataset(f)
        t = ds.valid_time.values
        assert str(t[0])[:13] == "1950-02-01T00" and str(t[-1])[:13] == "1950-02-28T23"
        # every value sits on its valid time (accum: relabelled from forecast steps)
        np.testing.assert_allclose(ds[var].values[:, 0, 0], _hours(t) + off, atol=0.5)
        with netCDF4.Dataset(f) as nc:
            vt = nc["valid_time"]
            assert vt.dtype == np.float64 and vt.standard_name == "time" and vt.axis == "T"
            assert vt.units.startswith("hours since 1900-01-01")
            assert "_FillValue" not in nc["latitude"].ncattrs()
            assert "coordinates" not in nc[var].ncattrs()
            assert nc[var].filters()["complevel"] == 4


@needs_grib
def test_convert_plev_and_first_month(tmp_path):
    import xarray as xr
    from era5_synth import write_month
    root = str(tmp_path)
    g = archive.grib_path(root, "plev", 1960, 4)
    os.makedirs(os.path.dirname(g))
    write_month(g, "plev", 1960, 4, ["z", "t"])
    assert sorted(cds.convert(g, root, "plev", 1960, 4, nvars=2)) == ["t(120)", "z(120)"]
    ds = xr.open_dataset(archive.nc_path(root, "plev", "t", 1960, 4))
    assert ds.t.dims[0] == "valid_time" and ds.sizes["isobaricInhPa"] == 2
    # 1940-01: accumulated fields start 07 UTC -> 737 of 744 hours accepted
    g = archive.grib_path(root, "sfc", 1940, 1)
    os.makedirs(os.path.dirname(g))
    write_month(g, "sfc", 1940, 1, ["t2m", "tp"])
    assert sorted(cds.convert(g, root, "sfc", 1940, 1, nvars=2)) == ["t2m(744)", "tp(737)"]


@needs_grib
def test_convert_refuses_truncated_and_keeps_existing(tmp_path):
    from era5_synth import write_month
    root = str(tmp_path)
    g = archive.grib_path(root, "sfc", 1950, 3)
    os.makedirs(os.path.dirname(g))
    write_month(g, "sfc", 1950, 3, ["t2m"], truncate_hours=100)
    with pytest.raises(ValueError, match="time steps"):
        cds.convert(g, root, "sfc", 1950, 3, nvars=1)
    assert not os.path.exists(archive.nc_path(root, "sfc", "t2m", 1950, 3))
    # existing NetCDF files are never overwritten
    write_month(g, "sfc", 1950, 3, ["t2m", "tp"])
    f = archive.nc_path(root, "sfc", "t2m", 1950, 3)
    os.makedirs(os.path.dirname(f))
    with open(f, "w") as fh:
        fh.write("existing")
    assert cds.convert(g, root, "sfc", 1950, 3, nvars=2) == ["tp(744)"]
    assert open(f).read() == "existing"
    with pytest.raises(ValueError, match="variables"):
        cds.convert(g, root, "sfc", 1950, 3, nvars=3)


# --------------------------------------------------------------------------- #
# downloader (fake CDS)
# --------------------------------------------------------------------------- #
def _fake_retrieve(calls, fail=()):
    from era5_synth import write_month

    def retrieve(kind, req, target):
        y, m = int(req["year"][0]), int(req["month"][0])
        calls.append((kind, y, m))
        if (y, m) in fail:
            raise RuntimeError("CDS says no")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        write_month(target + ".part", kind, y, m, ["t2m", "tp"])
        os.replace(target + ".part", target)
    return retrieve


@needs_grib
def test_runner_resumable(tmp_path):
    root = str(tmp_path)
    calls = []
    r = download.Runner(root, "sfc", variables=["2m_temperature", "total_precipitation"],
                        retrieve=_fake_retrieve(calls))
    assert r.run([(1950, 1), (1950, 2)])
    assert calls == [("sfc", 1950, 1), ("sfc", 1950, 2)] and sorted(r.ok) == ["195001", "195002"]
    for m in (1, 2):
        assert archive.is_done(root, "sfc", 1950, m)
        assert not os.path.exists(archive.grib_path(root, "sfc", 1950, m))   # temporary GRIB gone
        assert os.path.exists(archive.nc_path(root, "sfc", "tp", 1950, m))
    # rerun: done months skipped, nothing requested
    r2 = download.Runner(root, "sfc", variables=["2m_temperature", "total_precipitation"],
                         retrieve=_fake_retrieve(calls))
    assert r2.run([(1950, 1), (1950, 2)]) and len(calls) == 2 and r2.ok == []


@needs_grib
def test_runner_failures_and_leftover_grib(tmp_path):
    from era5_synth import write_month
    root = str(tmp_path)
    calls = []
    # a GRIB left from an interrupted run is converted without downloading
    g = archive.grib_path(root, "sfc", 1960, 6)
    os.makedirs(os.path.dirname(g))
    write_month(g, "sfc", 1960, 6, ["t2m", "tp"])
    # a truncated leftover GRIB fails conversion and is kept for inspection
    g2 = archive.grib_path(root, "sfc", 1960, 7)
    write_month(g2, "sfc", 1960, 7, ["t2m", "tp"], truncate_hours=48)
    r = download.Runner(root, "sfc", variables=["2m_temperature", "total_precipitation"],
                        retrieve=_fake_retrieve(calls, fail={(1960, 8)}))
    assert not r.run([(1960, 6), (1960, 7), (1960, 8)])
    assert calls == [("sfc", 1960, 8)]                       # only the month without GRIB
    assert r.ok == ["196006"] and sorted(r.failed) == ["196007", "196008"]
    assert archive.is_done(root, "sfc", 1960, 6)
    assert not archive.is_done(root, "sfc", 1960, 7) and os.path.exists(g2)
    assert not archive.is_done(root, "sfc", 1960, 8)
    assert not os.path.exists(archive.grib_path(root, "sfc", 1960, 8))


@needs_grib
def test_check_reports(tmp_path, capsys):
    root = str(tmp_path)
    calls = []
    r = download.Runner(root, "sfc", variables=["2m_temperature", "total_precipitation"],
                        retrieve=_fake_retrieve(calls))
    r.run([(1940, m) for m in range(1, 13)])
    done, miss = check.missing_months(root, "sfc", [1940, 1941], today=dt.date(2026, 12, 18))
    assert len(done) == 12 and miss == [(1941, m) for m in range(1, 13)]
    check.main(["--root", root, "--years", "1940", "1941", "--no-du"])
    out = capsys.readouterr().out
    assert "== sfc: 12 months done, 12 missing" in out
    assert "1941: all" in out and "qsub -t 1 sge/run_era5.sh" in out
    assert "qsub -t 30 sge/run_era5.sh" in out          # plev 1940-41 not there
