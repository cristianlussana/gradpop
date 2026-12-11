import numpy as np
import pytest

from gradpop.timeaxis import (from_datetime64, hours_in_month, month_bounds,
                              parse_units, regular_step_hours, start_to_end,
                              to_datetime64)


def test_parse_psl_units():
    what, ref = parse_units("hours since 1800-1-1 00:00:0.0")
    assert what == "hours" and ref.year == 1800 and ref.hour == 0


def test_era5_units_roundtrip():
    # ERA5 1950-07-01 00 UTC = 442632 hours since 1900-01-01 (from ncdump)
    t = to_datetime64([442632, 443375], "hours since 1900-01-01")
    assert str(t[0]) == "1950-07-01T00:00:00"
    assert str(t[1]) == "1950-07-31T23:00:00"
    assert np.allclose(from_datetime64(t, "hours since 1900-01-01"), [442632, 443375])


def test_psl_time_value():
    # PSL acpcp.1983.nc actual_range starts 1604136.0 hours since 1800-1-1
    t = to_datetime64([1604136.0], "hours since 1800-1-1 00:00:0.0")
    assert str(t[0]) == "1983-01-01T00:00:00"


def test_start_to_end():
    s = np.array(["1950-07-01T00", "1950-07-31T21"], dtype="datetime64[s]")
    end, b = start_to_end(s, 3)
    assert str(end[0]) == "1950-07-01T03:00:00"
    assert str(end[1]) == "1950-08-01T00:00:00"   # 21 UTC on 31 Jul -> 00 UTC 1 Aug
    assert np.all(b[:, 0] == s) and np.all(b[:, 1] == end)


def test_regular_step():
    t = np.arange(0, 24, 3).astype("timedelta64[h]") + np.datetime64("2000-01-01T00", "h")
    assert regular_step_hours(t) == 3
    with pytest.raises(ValueError):
        regular_step_hours(t[[0, 1, 3]])


def test_month_helpers():
    t0, t1 = month_bounds(1950, 12)
    assert str(t1) == "1951-01-01T00:00:00"
    assert hours_in_month(1950, 7) == 744
    assert hours_in_month(1952, 2) == 696
