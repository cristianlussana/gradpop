"""Check the time labelling of interval fields against a reference (ERA5).

The reference is hourly and END-labelled (ERA5: value at h covers h-1..h).
It is summed to 3-h periods ending at 00, 03, ..., 21 UTC and averaged onto
the coarser test grid. The test field (e.g. 20CRv3 apcp, labelled by START
according to its metadata) is then correlated with the reference at several
shifts: for a test value labelled s we take the reference period ending at
s + step + lag. The best lag tells the convention:
    lag 0      -> value at s covers [s, s+step)   (start-labelled)
    lag -step  -> value at s covers (s-step, s]   (end-labelled)
"""
from __future__ import annotations

import numpy as np


def hourly_to_3h_end(values, times, step_hours=3):
    """Sum end-labelled hourly values to end-labelled `step_hours` periods.

    values: (t, ...) hourly, times: datetime64 of the hourly values (ends).
    A period ending at T (T.hour % step == 0) needs the hours T-step+1 .. T,
    all present. Returns (sums, end_times).
    """
    times = np.asarray(times, dtype="datetime64[s]")
    hours = times.astype("int64") // 3600
    pos = {int(h): i for i, h in enumerate(hours)}
    ends = [h for h in hours if h % step_hours == 0
            and all((h - k) in pos for k in range(step_hours))]
    out = np.empty((len(ends),) + values.shape[1:], dtype=np.float64)
    for j, h in enumerate(ends):
        idx = [pos[int(h - k)] for k in range(step_hours)]
        out[j] = values[idx].sum(axis=0)
    end_times = (np.array(ends, dtype="int64") * 3600).astype("datetime64[s]")
    return out, end_times


def block_weights(src, tgt, half_width):
    """Weights (ntgt, nsrc) for a box mean of width 2*half_width around tgt.

    Source points strictly inside get weight 1, points on the edge 0.5
    (trapezoid rule for regular grids). Rows are normalised to sum 1.
    """
    src = np.asarray(src, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    d = np.abs(tgt[:, None] - src[None, :])
    w = np.where(d < half_width - 1e-6, 1.0, 0.0)
    w += np.where(np.abs(d - half_width) <= 1e-6, 0.5, 0.0)
    s = w.sum(axis=1, keepdims=True)
    s[s == 0] = np.nan
    return w / s


def coarsen(field, lat_src, lon_src, lat_tgt, lon_tgt, half_width=0.5):
    """Box-average (t, lat, lon) from a fine regular grid onto a coarse one."""
    wy = block_weights(lat_src, lat_tgt, half_width)
    wx = block_weights(lon_src, lon_tgt, half_width)
    return np.einsum("ij,tjk,lk->til", wy, field, wx)


def interior_mask(lat_tgt, lon_tgt, lat_src, lon_src, half_width=0.5):
    """True where the full averaging box lies inside the source grid."""
    lat_ok = ((lat_tgt - half_width >= lat_src.min() - 1e-6)
              & (lat_tgt + half_width <= lat_src.max() + 1e-6))
    lon_ok = ((lon_tgt - half_width >= lon_src.min() - 1e-6)
              & (lon_tgt + half_width <= lon_src.max() + 1e-6))
    return lat_ok[:, None] & lon_ok[None, :]


def _pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    a = a[ok] - a[ok].mean()
    b = b[ok] - b[ok].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def lag_table(test, test_times, ref, ref_end_times, step_hours=3,
              lags_hours=(-6, -3, 0, 3, 6), mask=None):
    """Correlations of test (labelled s) with ref ending at s + step + lag.

    test, ref: (t, lat, lon) on the same grid. Returns a list of dicts with
    lag, n (matched times), r_anom (pooled over space and time after removing
    each grid point's time mean) and r_mean (domain-mean time series).
    """
    test_times = np.asarray(test_times, dtype="datetime64[s]")
    ref_pos = {int(t): i for i, t in enumerate(np.asarray(ref_end_times, dtype="datetime64[s]").astype("int64"))}
    if mask is None:
        mask = np.ones(test.shape[1:], bool)
    rows = []
    for lag in lags_hours:
        want = (test_times + np.timedelta64(int((step_hours + lag) * 3600), "s")).astype("int64")
        ia = [i for i, w in enumerate(want) if int(w) in ref_pos]
        ib = [ref_pos[int(want[i])] for i in ia]
        if len(ia) < 3:
            rows.append(dict(lag=lag, n=len(ia), r_anom=np.nan, r_mean=np.nan))
            continue
        a = test[ia][:, mask]
        b = ref[ib][:, mask]
        a_an = a - np.nanmean(a, axis=0)
        b_an = b - np.nanmean(b, axis=0)
        rows.append(dict(
            lag=lag, n=len(ia),
            r_anom=_pearson(a_an.ravel(), b_an.ravel()),
            r_mean=_pearson(np.nanmean(a, axis=1), np.nanmean(b, axis=1)),
        ))
    return rows


def verdict(rows, step_hours=3):
    """'start', 'end' or 'unclear' from a lag_table (by r_anom)."""
    r = {row["lag"]: row["r_anom"] for row in rows}
    finite = {k: v for k, v in r.items() if np.isfinite(v)}
    if not finite:
        return "unclear"
    best = max(finite, key=finite.get)
    if best == 0:
        return "start"
    if best == -step_hours:
        return "end"
    return "unclear"
