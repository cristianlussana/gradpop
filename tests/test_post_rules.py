"""gradpop.post.rules and derive: day definitions, NORA3 rules, BitRound, derived fields."""
import datetime as dt

import numpy as np
import pytest

from gradpop.post import derive as DV
from gradpop.post import rules as R


def test_windows_and_stamps():
    d = dt.date(2020, 3, 1)
    assert R.window("0606", d) == (dt.datetime(2020, 2, 29, 6), dt.datetime(2020, 3, 1, 6))
    assert R.window("1818", d) == (dt.datetime(2020, 2, 29, 18), dt.datetime(2020, 3, 1, 18))
    assert R.window("0000", d) == (dt.datetime(2020, 3, 1), dt.datetime(2020, 3, 2))
    assert R.stamps("0606", d) == [dt.datetime(2020, 2, 29, 6), dt.datetime(2020, 2, 29, 12),
                                   dt.datetime(2020, 2, 29, 18), dt.datetime(2020, 3, 1, 0),
                                   dt.datetime(2020, 3, 1, 6)]
    assert R.DEFINITIONS["0606"][1] == "end" and R.DEFINITIONS["0000"][1] == "start"


def test_rules_as_nora3():
    rng = np.random.default_rng(0)
    s = [rng.normal(size=(3, 4)).astype(np.float32) for _ in range(5)]
    np.testing.assert_allclose(R.aggregate("sum", s), s[1] + s[2] + s[3] + s[4], rtol=1e-6)
    np.testing.assert_allclose(R.aggregate("mean4", s), (s[1] + s[2] + s[3] + s[4]) / 4, rtol=1e-6)
    np.testing.assert_allclose(R.aggregate("max4", s), np.max(s[1:], axis=0))
    np.testing.assert_allclose(R.aggregate("min4", s), np.min(s[1:], axis=0))
    np.testing.assert_allclose(R.aggregate("trap", s),
                               (s[0] / 2 + s[1] + s[2] + s[3] + s[4] / 2) / 4, rtol=1e-6)
    # weights 1/8 1/4 1/4 1/4 1/8: a constant stays constant, s0 counts half
    c = [np.full(2, 7.0)] * 5
    assert np.allclose(R.aggregate("trap", c), 7.0)
    with pytest.raises(ValueError):
        R.aggregate("uvdir", s)
    with pytest.raises(ValueError):
        R.aggregate("sum", s[:4])
    assert set(R.CELL_METHODS) == set(R.RULES)


def test_bitround():
    a = np.array([0.0, 1.0, 280.123456, -3.3e-5, np.nan], dtype=np.float32)
    assert np.array_equal(R.bitround(a, 23), a, equal_nan=True)
    b = R.bitround(a, 12)
    assert b[0] == 0.0 and np.isnan(b[4]) and b[1] == 1.0
    assert np.all(np.abs(b[:4] - a[:4]) <= np.abs(a[:4]) * 2.0 ** -13 + 1e-30)
    assert (b[2:3].view(np.uint32) & np.uint32((1 << 11) - 1)) == 0      # trailing bits zero


def test_humidity():
    q = DV.q_from_dewpoint(273.16, 1.0e5)                 # e = 611.21 Pa
    assert q == pytest.approx(0.621981 * 611.21 / (1.0e5 - 0.378019 * 611.21), rel=1e-5)
    t, p = np.array([250.0, 280.0, 300.0]), np.array([5.0e4, 8.5e4, 1.0e5])
    np.testing.assert_allclose(DV.rh_from_q(DV.q_from_dewpoint(t, p), t, p), 1.0, rtol=1e-5)
    assert DV.rh_from_q(DV.q_from_dewpoint(270.0, 9e4), 280.0, 9e4) < 1.0


def test_wind_direction_from():
    u = np.array([0.0, -1.0, 0.0, 1.0])
    v = np.array([-1.0, 0.0, 1.0, 0.0])
    # wind from north (blowing south), from east, from south, from west
    np.testing.assert_allclose(DV.direction(u, v), [0.0, 90.0, 180.0, 270.0], atol=1e-4)
    np.testing.assert_allclose(DV.speed([3.0], [-4.0]), [5.0])
