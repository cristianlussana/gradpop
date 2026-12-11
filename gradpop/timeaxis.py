"""Time-axis conventions.

Target convention (as ERA5 in our archive): accumulated / mean / max / min
values are labelled by the END of their interval, with time_bnds = (end-dt, end].
Sources that label by the START (20CRv3 at PSL: coordinate_defines = "start")
are relabelled with start_to_end().
"""
from __future__ import annotations

import datetime as dt

import numpy as np

_UNIT_FACTOR = {"hours": 3600.0, "days": 86400.0, "minutes": 60.0, "seconds": 1.0}


def parse_units(units: str):
    """'hours since 1800-1-1 00:00:0.0' -> ('hours', datetime(1800,1,1))."""
    what, _, ref = units.partition(" since ")
    what = what.strip().lower()
    if what not in _UNIT_FACTOR:
        raise ValueError(f"unsupported time units: {units!r}")
    ref = ref.strip()
    date_part, _, time_part = ref.partition(" ")
    if "T" in date_part:
        date_part, _, time_part = date_part.partition("T")
    y, m, d = (int(x) for x in date_part.split("-"))
    hh = mm = 0
    ss = 0.0
    time_part = time_part.strip().rstrip("Z")
    if time_part:
        bits = time_part.split(":")
        hh = int(bits[0])
        mm = int(bits[1]) if len(bits) > 1 else 0
        ss = float(bits[2]) if len(bits) > 2 else 0.0
    ref_dt = dt.datetime(y, m, d, hh, mm) + dt.timedelta(seconds=ss)
    return what, ref_dt


def to_datetime64(values, units: str):
    """Numeric times (any 'X since ...' units) -> numpy datetime64[s] (UTC)."""
    what, ref = parse_units(units)
    sec = np.rint(np.asarray(values, dtype=np.float64) * _UNIT_FACTOR[what]).astype("int64")
    return np.datetime64(ref, "s") + sec.astype("timedelta64[s]")


def from_datetime64(times, units: str):
    """numpy datetime64 -> numeric values in the given units."""
    what, ref = parse_units(units)
    delta = (np.asarray(times, dtype="datetime64[s]") - np.datetime64(ref, "s")).astype("int64")
    return delta / _UNIT_FACTOR[what]


def start_to_end(times, step_hours: float = 3.0):
    """Relabel start-labelled intervals to end labels.

    times: datetime64 interval starts. Returns (end, bounds) with
    bounds[:, 0] = start, bounds[:, 1] = end = start + step.
    """
    start = np.asarray(times, dtype="datetime64[s]")
    step = np.timedelta64(int(round(step_hours * 3600)), "s")
    end = start + step
    return end, np.stack([start, end], axis=-1)


def regular_step_hours(times):
    """Return the constant step in hours, or raise if the axis is irregular."""
    t = np.asarray(times, dtype="datetime64[s]").astype("int64")
    if t.size < 2:
        raise ValueError("need at least 2 times")
    d = np.diff(t)
    if not np.all(d == d[0]):
        raise ValueError("irregular time axis")
    return d[0] / 3600.0


def month_bounds(year: int, month: int):
    """First instant of the month and of the next month (datetime64[s])."""
    t0 = np.datetime64(f"{year:04d}-{month:02d}-01T00:00:00", "s")
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    t1 = np.datetime64(f"{ny:04d}-{nm:02d}-01T00:00:00", "s")
    return t0, t1


def hours_in_month(year: int, month: int):
    t0, t1 = month_bounds(year, month)
    return int((t1 - t0).astype("int64") // 3600)
