from gradpop.c20crv3 import catalog


def test_variable_list():
    assert len(catalog.SFC) == 21
    assert len(catalog.PLEVV) == 6
    assert len(catalog.CONST) == 2
    keys = [v.key for v in catalog.ALL]
    assert len(keys) == len(set(keys))
    prefixes = {v.prefix for v in catalog.ALL}
    for dropped in ("runoff", "ssrunoff", "acpcp", "prate", "cprat", "cpofp", "rhum.2m", "rhum"):
        assert dropped not in prefixes
    assert {"apcp", "weasd", "snod", "shum.2m"} <= prefixes
    assert [v.key for v in catalog.PLEVV] == ["air", "hgt", "shum", "uwnd", "vwnd", "omega"]


def test_levels():
    assert catalog.BY_KEY["air"].levels == [1000, 975, 950, 925, 900, 850, 700, 500, 300]
    assert catalog.BY_KEY["air2m"].levels is None


def test_kinds():
    k = {v.key: v.kind for v in catalog.ALL}
    assert k["apcp"] == "accum"
    assert k["tmax2m"] == "max" and k["tmin2m"] == "min"
    assert k["dswrf"] == k["dlwrf"] == k["lhtfl"] == k["shtfl"] == "mean"
    assert k["weasd"] == k["snod"] == "inst" and k["air2m"] == "inst"


def test_task_years():
    ys = catalog.task_years()
    assert len(ys) == 180 and len(set(ys)) == 180
    assert catalog.year_for_task(1) == 1940
    assert catalog.year_for_task(76) == 2015
    assert catalog.year_for_task(77) == 1939
    assert catalog.year_for_task(180) == 1836
    for y in (1836, 1939, 1940, 1980, 1981, 2015):
        assert catalog.year_for_task(catalog.task_for_year(y)) == y


def test_production_stream():
    assert catalog.production_stream(1836) == "1836-1840"
    assert catalog.production_stream(1840) == "1836-1840"
    assert catalog.production_stream(1841) == "1841-1845"
    assert catalog.production_stream(1953) == "1951-1955"
    assert catalog.production_stream(2015) == "2011-2015"


def test_flux_file_names():
    # PSL names (dry run 12 Dec 2026): sfcFlxSI/lhtfl.1950.nc, shtfl.1950.nc (no ".sfc")
    assert catalog.candidate_relpaths(catalog.BY_KEY["lhtfl"], 1950) == ["sfcFlxSI/lhtfl.1950.nc"]
    assert catalog.candidate_relpaths(catalog.BY_KEY["shtfl"], 1990) == ["sfcFlxMO/shtfl.1990.nc"]
    assert catalog.candidate_relpaths(catalog.BY_KEY["dswrf"], 1950) == ["sfcFlxSI/dswrf.sfc.1950.nc"]


def test_candidate_relpaths():
    v = catalog.BY_KEY["prmsl"]
    assert catalog.candidate_relpaths(v, 1950) == ["miscSI/prmsl.1950.nc", "sfcSI/prmsl.1950.nc"]
    assert catalog.candidate_relpaths(v, 1990)[0] == "miscMO/prmsl.1990.nc"
    assert catalog.candidate_relpaths(catalog.BY_KEY["air"], 1836) == ["prsSI/air.1836.nc"]
    assert catalog.candidate_relpaths(catalog.BY_KEY["land"])[0] == "timeInvariantSI/land.nc"


def test_kind_hint():
    assert catalog.kind_hint("3-hourly accumulated total precipitation at surface") == "accum"
    assert catalog.kind_hint("3-hourly Maximum temperature at 2 m") == "max"
    assert catalog.kind_hint("3-hourly average downward shortwave") == "mean"
    assert catalog.kind_hint("Pressure reduced to MSL") is None
    # snow on the ground is a state although PSL says "accumulated" (dry run 12 Dec 2026)
    assert catalog.kind_hint("3-hourly accumulated Snow Depth at Surface") is None
    assert catalog.kind_hint("3-hourly Water Equiv. of Accum. Snow Depth at surface") is None
    assert catalog.kind_hint("") is None


def test_land_only():
    assert {v.key for v in catalog.ALL if v.land_only} == {"snod", "snowc"}
