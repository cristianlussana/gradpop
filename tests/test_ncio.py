import numpy as np
import netCDF4
import pytest

from gradpop.ncio import read_box, write_box
from gradpop.timeaxis import month_bounds, to_datetime64
from synth import LEVELS_28, psl_times, write_psl


def _encoded(times, levels, lat, lon):
    """value = lat*1000 + lon (+ level/1e4), so we can check positions."""
    la = lat[:, None]
    lo = lon[None, :]
    base = (la * 1000 + lo).astype(np.float32)
    if levels is None:
        return np.broadcast_to(base, (times.size,) + base.shape).copy()
    out = np.empty((times.size, len(levels)) + base.shape, np.float32)
    for k, L in enumerate(levels):
        out[:, k] = base + L / 1e4
    return out


def test_read_box_2d_and_month_selection(tmp_path):
    lat = np.arange(90, -90.5, -1.0)
    lon = np.arange(0, 360, 1.0)
    times = psl_times(1950, 7, extra_days=2)          # a bit of August too
    p = tmp_path / "apcp.1950.nc"
    write_psl(p, "apcp", times, _encoded(times, None, lat, lon))
    t0, t1 = month_bounds(1950, 7)
    with netCDF4.Dataset(p) as ds:
        r = read_box(ds, "apcp", t0, t1)
    assert r["data"].shape == (248, 56, 96)
    assert r["lat"][0] == 85 and r["lat"][-1] == 30
    assert r["lon"][0] == -30 and r["lon"][-1] == 65
    # point (lat 60, lon -10) must hold the source value at lon 350
    i = list(r["lat"]).index(60)
    j = list(r["lon"]).index(-10)
    assert r["data"][5, i, j] == np.float32(60 * 1000 + 350)
    assert r["n_reads"] == 2
    assert r["time_attrs"]["coordinate_defines"] == "start"


def test_read_box_levels_subset(tmp_path):
    lat = np.arange(90, -90.5, -1.0)
    lon = np.arange(0, 360, 1.0)
    times = psl_times(1950, 7)[:16]
    p = tmp_path / "air.1950.nc"
    write_psl(p, "air", times, _encoded(times, LEVELS_28, lat, lon), levels=LEVELS_28)
    want = [1000, 950, 925, 900, 850, 700, 500, 300]
    with netCDF4.Dataset(p) as ds:
        r = read_box(ds, "air", levels=want)
    assert r["data"].shape == (16, 8, 56, 96)
    assert np.allclose(r["levels"], want)
    assert np.isclose(r["data"][0, 6, 0, 0], 85 * 1000 + 330 + 500 / 1e4)
    assert r["n_reads"] == 16


def test_missing_value_becomes_nan(tmp_path):
    lat = np.arange(90, -90.5, -1.0)
    lon = np.arange(0, 360, 1.0)
    times = psl_times(1950, 7)[:8]
    d = _encoded(times, None, lat, lon)
    d[3, 5, 335] = -9.96921e36       # inside the box (lat 85, lon 335)
    p = tmp_path / "x.nc"
    write_psl(p, "x", times, d)
    with netCDF4.Dataset(p) as ds:
        r = read_box(ds, "x")
    assert np.isnan(r["data"][3, 0, 5])
    assert np.isfinite(r["data"]).sum() == r["data"].size - 1


def test_write_box_start_label_is_shifted_to_end(tmp_path):
    lat = np.arange(90, -90.5, -1.0)
    lon = np.arange(0, 360, 1.0)
    times = psl_times(1950, 7)
    p = tmp_path / "apcp.nc"
    write_psl(p, "apcp", times, _encoded(times, None, lat, lon))
    with netCDF4.Dataset(p) as ds:
        r = read_box(ds, "apcp")
    out = tmp_path / "out.nc"
    write_box(out, r, "apcp", "accum", label="start")
    with netCDF4.Dataset(out) as ds:
        t = to_datetime64(ds["time"][:], ds["time"].units)
        b = to_datetime64(ds["time_bnds"][:], ds["time_bnds"].units)
        assert str(t[0]) == "1950-07-01T03:00:00"
        assert str(t[-1]) == "1950-08-01T00:00:00"
        assert str(b[0, 0]) == "1950-07-01T00:00:00"
        assert ds["apcp"].shape == (248, 56, 96)
        assert "valid_range" not in ds["apcp"].ncattrs()
        assert ds["latitude"][0] == 85 and ds["longitude"][0] == -30


def test_write_box_instantaneous_keeps_times(tmp_path):
    lat = np.arange(90, -90.5, -1.0)
    lon = np.arange(0, 360, 1.0)
    times = psl_times(1950, 7)[:8]
    p = tmp_path / "t2m.nc"
    write_psl(p, "air", times, _encoded(times, None, lat, lon), start_labelled=False)
    with netCDF4.Dataset(p) as ds:
        r = read_box(ds, "air")
    out = tmp_path / "out.nc"
    write_box(out, r, "air", "inst")
    with netCDF4.Dataset(out) as ds:
        t = to_datetime64(ds["time"][:], ds["time"].units)
        assert str(t[0]) == "1950-07-01T00:00:00"
        assert "time_bnds" not in ds.variables


def test_write_box_end_label_keeps_times(tmp_path):
    lat = np.arange(90, -90.5, -1.0)
    lon = np.arange(0, 360, 1.0)
    times = psl_times(1950, 7)
    p = tmp_path / "apcp.nc"
    write_psl(p, "apcp", times, _encoded(times, None, lat, lon))   # says "start"
    with netCDF4.Dataset(p) as ds:
        r = read_box(ds, "apcp")
    out = tmp_path / "out.nc"
    write_box(out, r, "apcp", "accum", label="end")                # attribute ignored
    with netCDF4.Dataset(out) as ds:
        t = to_datetime64(ds["time"][:], ds["time"].units)
        b = to_datetime64(ds["time_bnds"][:], ds["time_bnds"].units)
        assert str(t[0]) == "1950-07-01T00:00:00"
        assert str(t[-1]) == "1950-07-31T21:00:00"
        assert str(b[0, 0]) == "1950-06-30T21:00:00" and str(b[0, 1]) == "1950-07-01T00:00:00"
        assert "end" in ds.getncattr("source_time_label")


def test_write_box_needs_explicit_label(tmp_path):
    lat = np.arange(90, -90.5, -1.0)
    lon = np.arange(0, 360, 1.0)
    times = psl_times(1950, 7)[:8]
    p = tmp_path / "apcp.nc"
    write_psl(p, "apcp", times, _encoded(times, None, lat, lon))
    with netCDF4.Dataset(p) as ds:
        r = read_box(ds, "apcp")
    with pytest.raises(ValueError):
        write_box(tmp_path / "out.nc", r, "apcp", "accum")
    assert not (tmp_path / "out.nc").exists()


def test_write_box_failure_leaves_no_file(tmp_path, monkeypatch):
    import gradpop.ncio as ncio
    lat = np.arange(90, -90.5, -1.0)
    lon = np.arange(0, 360, 1.0)
    times = psl_times(1950, 7)[:8]
    p = tmp_path / "t.nc"
    write_psl(p, "air", times, _encoded(times, None, lat, lon))
    with netCDF4.Dataset(p) as ds:
        r = read_box(ds, "air")

    def boom(path, *a, **k):
        open(path, "w").write("partial")
        raise RuntimeError("NetCDF: HDF error")

    monkeypatch.setattr(ncio, "_write", boom)
    with pytest.raises(RuntimeError):
        ncio.write_box(tmp_path / "out.nc", r, "air", "inst")
    assert sorted(x.name for x in tmp_path.iterdir()) == ["t.nc"]
