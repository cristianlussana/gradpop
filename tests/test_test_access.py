"""End-to-end runs of the step-0 script against synthetic local files.

The network functions of gradpop.c20crv3.psl are replaced so that every
'URL' is a local file; NCSS then returns the whole synthetic file and the
script cuts the box itself, which exercises the same code path.
The synthetic interval fields are END-labelled, like the real PSL files.
"""
import glob
import json
import os
import shutil

import numpy as np
import pytest

from gradpop import paths
from gradpop.c20crv3 import psl, test_access
from synth import era5_and_psl_pair, write_era5, write_psl


def _build(base, year=1950, month=7, start_labelled=False):
    """Write synthetic PSL-like and ERA5-like files under base (once per session)."""
    src = base / "psl"
    lat = np.arange(90, 19.5, -1.0)              # 90..20: enough for the box, smaller files
    hourly, hours, elat, elon, glob_, times = era5_and_psl_pair(
        year, month, start_labelled, res=1.0, lat_psl=lat)
    files = {
        "apcp": src / psl.relpath("apcp", year),
        "dswrf": src / psl.relpath("dswrf", year),
        "t2m": src / psl.relpath("t2m", year),
        "apcp_spread": src / psl.relpath("apcp", year, spread=True),
    }
    for p in files.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    # PSL files claim coordinate_defines="start" whatever the truth is
    write_psl(files["apcp"], "apcp", times, glob_, lat=lat)
    write_psl(files["dswrf"], "dswrf", times, glob_ * 100, lat=lat)
    write_psl(files["t2m"], "air", times, np.full_like(glob_, 280.0), lat=lat)
    write_psl(files["apcp_spread"], "apcp", times, glob_ * 0.1, lat=lat)
    era = base / "era5"
    for var, fac in (("tp", 1e-3), ("ssrd", 3600.0)):
        p = era / var / f"{year}" / f"era5_sfc_{var}_{year}{month:02d}.nc"
        p.parent.mkdir(parents=True, exist_ok=True)
        write_era5(p, var, hours, hourly * fac, elat, elon)
    return src, era


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """{'end': (src, era5), 'start': (src, era5)}, built once per test session."""
    return {
        "end": _build(tmp_path_factory.mktemp("synth_end"), start_labelled=False),
        "start": _build(tmp_path_factory.mktemp("synth_start"), start_labelled=True),
    }


def _setup(synthetic, monkeypatch, which="end"):
    src, era = synthetic[which]

    def local(key, yr, spread=False):
        return str(src / psl.relpath(key, yr, spread))

    monkeypatch.setattr(psl, "opendap_url", local)
    monkeypatch.setattr(psl, "https_url", local)
    monkeypatch.setattr(psl, "ncss_url",
                        lambda key, yr, bbox, a, b, accept="", spread=False: local(key, yr, spread))

    def fake_fetch(url, dest, **kw):
        shutil.copy(url, dest)
        return os.path.getsize(dest), 0.01

    monkeypatch.setattr(psl, "fetch", fake_fetch)
    # pytest's tmp_path may be under /tmp on a laptop/CI; allow it in tests
    monkeypatch.setattr(paths, "is_tmp", lambda p: False)
    return era


def _main(args, capsys):
    code = test_access.main(args)
    return code, capsys.readouterr().out


def test_end_to_end_all_methods(synthetic, tmp_path, monkeypatch, capsys):
    era = _setup(synthetic, monkeypatch)
    out = tmp_path / "out"
    code, text = _main(["--months", "1950-07", "--files", "apcp", "dswrf", "t2m",
                        "--methods", "opendap", "ncss2", "ncss1", "https",
                        "--era5-root", str(era), "--outdir", str(out)], capsys)
    assert code == 0, text
    assert "exit code 0" in text
    assert text.count("verdict: end-labelled") == 2
    summary = json.load(open(out / "summary.json"))
    methods = {(s["file"], s["method"]) for s in summary}
    for m in ("opendap", "ncss2", "ncss1", "https"):
        assert ("apcp", m) in methods
    assert ("t2m", "https") not in methods            # https only once
    for m in ("opendap", "ncss2", "https"):           # spread routes
        assert ("spread_apcp", m) in methods
    lc = [s for s in summary if s["method"] == "labelcheck"]
    assert {s["file"] for s in lc} == {"apcp", "dswrf"}
    assert all(s["verdict"] == "end" and s["expected"] == "end" for s in lc)
    # archive-format file: end-labelled, times kept
    assert (out / "nc" / "20crv3_apcp_195007.nc").exists()
    # raw downloads deleted by default
    assert os.listdir(out / "raw") == []
    # log file in outdir with the same content as stdout
    logs = glob.glob(str(out / "test_access_*.log"))
    assert len(logs) == 1
    assert "exit code 0" in open(logs[0]).read()


def test_default_methods_are_opendap_ncss2(synthetic, tmp_path, monkeypatch, capsys):
    era = _setup(synthetic, monkeypatch)
    out = tmp_path / "out"
    code, text = _main(["--months", "1950-07", "--files", "apcp", "--spread-file", "",
                        "--era5-root", str(era), "--outdir", str(out)], capsys)
    assert code == 0, text
    summary = json.load(open(out / "summary.json"))
    assert {s["method"] for s in summary if s["file"] == "apcp"} == {"opendap", "ncss2", "labelcheck"}


def test_keep_raw(synthetic, tmp_path, monkeypatch, capsys):
    era = _setup(synthetic, monkeypatch)
    out = tmp_path / "out"
    code, text = _main(["--months", "1950-07", "--files", "apcp", "--methods", "ncss2",
                        "--spread-file", "", "--keep-raw",
                        "--era5-root", str(era), "--outdir", str(out)], capsys)
    assert code == 0, text
    assert len(os.listdir(out / "raw")) == 2


def test_start_labelled_source_is_flagged(synthetic, tmp_path, monkeypatch, capsys):
    era = _setup(synthetic, monkeypatch, 'start')
    code, text = _main(["--months", "1950-07", "--files", "apcp", "--methods", "opendap",
                        "--spread-file", "", "--era5-root", str(era),
                        "--outdir", str(tmp_path / "out")], capsys)
    assert code == 1
    assert "verdict: start-labelled" in text
    assert "label check apcp: start-labelled, expected end" in text


def test_write_error_does_not_abort(synthetic, tmp_path, monkeypatch, capsys):
    era = _setup(synthetic, monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("NetCDF: HDF error")

    monkeypatch.setattr(test_access, "write_box", boom)
    code, text = _main(["--months", "1950-07", "--files", "apcp", "t2m", "--methods", "opendap",
                        "--spread-file", "", "--era5-root", str(era),
                        "--outdir", str(tmp_path / "out")], capsys)
    assert code == 1
    assert text.count("HDF error") >= 2               # both files reported
    assert "verdict: end-labelled" in text            # run continued to the label check
    assert "exit code 1" in text


def test_missing_era5_is_skipped(synthetic, tmp_path, monkeypatch, capsys):
    _setup(synthetic, monkeypatch)
    code, text = _main(["--months", "1950-07", "--files", "apcp", "--methods", "opendap",
                        "--spread-file", "", "--era5-root", str(tmp_path / "nothing"),
                        "--outdir", str(tmp_path / "out")], capsys)
    assert code == 0, text
    assert "ERA5 file not found, skipped" in text


def test_failure_reported(synthetic, tmp_path, monkeypatch, capsys):
    _setup(synthetic, monkeypatch)
    code, text = _main(["--months", "1950-07", "--files", "acpcp", "--methods", "opendap",
                        "--spread-file", "", "--outdir", str(tmp_path / "out")], capsys)
    assert code == 1
    assert "FAILED" in text and "exit code 1" in text


def test_refuses_tmp(capsys):
    code = test_access.main(["--outdir", "/tmp/gradpop_test"])
    err = capsys.readouterr().err
    assert code == 2
    assert "never write to /tmp" in err
