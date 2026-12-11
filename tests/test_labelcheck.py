import numpy as np

from gradpop.labelcheck import (block_weights, coarsen, hourly_to_3h_end,
                                interior_mask, lag_table, verdict)
from synth import era5_and_psl_pair


def test_hourly_to_3h_end():
    t = np.arange(np.datetime64("1950-07-01T00", "s"), np.datetime64("1950-07-02T00", "s"),
                  np.timedelta64(3600, "s"))
    v = np.arange(24, dtype=float)[:, None]        # value = hour of period end
    s, e = hourly_to_3h_end(v, t, 3)
    # first full period ends 03 UTC: hours 01, 02, 03
    assert str(e[0]) == "1950-07-01T03:00:00"
    assert s[0, 0] == 1 + 2 + 3
    # last full period in the day ends 21 UTC (22, 23 have no 00 UTC partner)
    assert str(e[-1]) == "1950-07-01T21:00:00"
    assert len(e) == 7


def test_block_weights_trapezoid():
    src = np.arange(85, 29.9, -0.25)
    w = block_weights(src, np.array([60.0]), 0.5)
    nz = w[0][w[0] > 0]
    assert nz.size == 5
    assert np.isclose(w[0].sum(), 1.0)
    assert np.isclose(nz.max() / nz.min(), 2.0)


def test_coarsen_constant_and_mask():
    lat = np.arange(85, 29.9, -0.25)
    lon = np.arange(-30, 65.01, 0.25)
    f = np.full((2, lat.size, lon.size), 7.0)
    lat1 = np.arange(85, 29.5, -1.0)
    lon1 = np.arange(-30, 65.5, 1.0)
    c = coarsen(f, lat, lon, lat1, lon1)
    assert np.allclose(c, 7.0)
    m = interior_mask(lat1, lon1, lat, lon)
    assert not m[0].any() and not m[:, 0].any() and m[1:-1, 1:-1].all()


def _run(start_labelled):
    hourly, hours, elat, elon, glob, times = era5_and_psl_pair(1950, 7, start_labelled, res=1.0)
    s, e = hourly_to_3h_end(hourly, hours, 3)
    lat1 = np.arange(85, 29.5, -1.0)
    lon1 = np.arange(-30, 65.5, 1.0)
    ref = coarsen(s, elat, elon, lat1, lon1)
    ila = [int(90 - L) for L in lat1]
    ilo = [int(L % 360) for L in lon1]
    test = glob[:, ila][:, :, ilo]
    return lag_table(test, times, ref, e, 3)


def test_verdict_start():
    rows = _run(True)
    assert verdict(rows) == "start"
    best = max(rows, key=lambda r: r["r_anom"])
    assert best["lag"] == 0 and best["r_anom"] > 0.9


def test_verdict_end():
    assert verdict(_run(False)) == "end"
