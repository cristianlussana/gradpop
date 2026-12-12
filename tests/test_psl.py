import urllib.parse

import numpy as np

from gradpop.c20crv3 import psl


def test_stream():
    assert psl.stream(1836) == "SI"
    assert psl.stream(1980) == "SI"
    assert psl.stream(1981) == "MO"


def test_paths_and_urls():
    assert psl.relpath("apcp", 1950) == "accumsSI/apcp.1950.nc"
    assert psl.relpath("dswrf", 1990) == "sfcFlxMO/dswrf.sfc.1990.nc"
    assert psl.relpath("t2m", 1950) == "2mSI/air.2m.1950.nc"
    assert psl.relpath("air_prs", 1950) == "prsSI/air.1950.nc"
    assert psl.relpath("apcp", 1950, spread=True) == "spreads/accumsSI/apcp.1950.nc"
    assert psl.opendap_url("acpcp", 1983) == \
        "https://psl.noaa.gov/thredds/dodsC/Datasets/20thC_ReanV3/accumsMO/acpcp.1983.nc"
    assert psl.https_url("apcp", 1950) == \
        "https://downloads.psl.noaa.gov/Projects/20CRv3/accumsSI/apcp.1950.nc"


def test_ncss_url():
    t0 = np.datetime64("1950-07-01T00:00:00", "s")
    t1 = np.datetime64("1950-07-31T21:00:00", "s")
    u = psl.ncss_url("apcp", 1950, dict(north=85, south=30, west=-30, east=65), t0, t1)
    base, q = u.split("?")
    assert base == "https://psl.noaa.gov/thredds/ncss/grid/Datasets/20thC_ReanV3/accumsSI/apcp.1950.nc"
    q = dict(urllib.parse.parse_qsl(q))
    assert q["var"] == "apcp" and q["west"] == "-30" and q["east"] == "65"
    assert q["time_start"] == "1950-07-01T00:00:00Z"
    assert q["time_end"] == "1950-07-31T21:00:00Z"
    assert q["accept"] == "netcdf4-classic"


def test_plev():
    assert psl.PLEV == [1000, 975, 950, 925, 900, 850, 700, 500, 300]


def test_labels():
    assert psl.INTERVAL_LABEL == "end"
    assert psl.label("apcp") == "end"
    assert psl.label("dswrf") == "end"
    assert psl.label("tmax2m") == "end"
    assert psl.label("t2m") is None
    assert psl.label("air_prs") is None
