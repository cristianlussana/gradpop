"""Synthetic PSL-like (global 1°, 0..359, 90 -> -90, start-labelled) and
ERA5-like (hourly, end-labelled, bigeu box) files for the tests."""
import numpy as np
import netCDF4

from gradpop.labelcheck import coarsen, hourly_to_3h_end
from gradpop.timeaxis import from_datetime64, month_bounds

PSL_UNITS = "hours since 1800-1-1 00:00:0.0"
LEVELS_28 = [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450,
             400, 350, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10, 5, 1]


def psl_times(year, month, extra_days=0):
    t0, t1 = month_bounds(year, month)
    t1 = t1 + np.timedelta64(extra_days * 86400, "s")
    return np.arange(t0, t1, np.timedelta64(3 * 3600, "s"))


def write_psl(path, var, times, data, levels=None, lat=None, start_labelled=True):
    """data: (t, [lev], 181 or len(lat), 360)."""
    lat = np.arange(90, -90.5, -1.0) if lat is None else lat
    lon = np.arange(0, 360, 1.0)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", None)
        if levels is not None:
            ds.createDimension("level", len(levels))
        ds.createDimension("lat", lat.size)
        ds.createDimension("lon", lon.size)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = PSL_UNITS
        if start_labelled:
            t.coordinate_defines = "start"
        t[:] = from_datetime64(times, PSL_UNITS)
        if levels is not None:
            lv = ds.createVariable("level", "f4", ("level",))
            lv[:] = levels
        ds.createVariable("lat", "f4", ("lat",))[:] = lat
        ds.createVariable("lon", "f4", ("lon",))[:] = lon
        dims = ("time",) + (("level",) if levels is not None else ()) + ("lat", "lon")
        v = ds.createVariable(var, "f4", dims, fill_value=np.float32(-9.96921e36))
        v.long_name = f"synthetic {var}"
        v.units = "kg/m^2"
        v.valid_range = np.array([0, 100], "f4")
        v[:] = data


def write_era5(path, var, times, data, lat, lon):
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("valid_time", times.size)
        ds.createDimension("latitude", lat.size)
        ds.createDimension("longitude", lon.size)
        t = ds.createVariable("valid_time", "i8", ("valid_time",))
        t.units = "hours since 1900-01-01"
        t[:] = from_datetime64(times, "hours since 1900-01-01").astype("int64")
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        ds.createVariable(var, "f4", ("valid_time", "latitude", "longitude"))[:] = data


def era5_and_psl_pair(year, month, start_labelled=True, res=0.5, seed=0, lat_psl=None):
    """Hourly end-labelled 'ERA5' field on the box and a matching global 1°
    3-hourly field labelled by start (or by end if start_labelled=False)."""
    rng = np.random.default_rng(seed)
    t0, t1 = month_bounds(year, month)
    hours = np.arange(t0, t1, np.timedelta64(3600, "s")) + np.timedelta64(3600, "s")
    hours = np.concatenate([[t0], hours[:-1]])   # 00 .. 23 like ERA5 files
    elat = np.arange(85, 29.99, -res)
    elon = np.arange(-30, 65.01, res)
    hourly = rng.gamma(0.5, 1.0, size=(hours.size, elat.size, elon.size)).astype(np.float32)

    sums, ends = hourly_to_3h_end(hourly, hours, 3)
    lat1 = np.arange(85, 29.5, -1.0)
    lon1 = np.arange(-30, 65.5, 1.0)
    c = coarsen(sums, elat, elon, lat1, lon1)

    lat_g = np.arange(90, -90.5, -1.0) if lat_psl is None else lat_psl
    times = psl_times(year, month)
    glob = np.zeros((times.size, lat_g.size, 360), np.float32)
    end_pos = {int(e): i for i, e in enumerate(ends.astype("int64"))}
    ila = [int(np.where(np.isclose(lat_g, L))[0][0]) for L in lat1]
    ilo = [int(L % 360) for L in lon1]
    for k, s in enumerate(times):
        e = s + np.timedelta64(3 * 3600, "s") if start_labelled else s
        j = end_pos.get(int(e.astype("int64")))
        if j is None:
            continue
        glob[k][np.ix_(ila, ilo)] = c[j] + rng.normal(0, 0.05, c[j].shape)
    return hourly, hours, elat, elon, glob, times
