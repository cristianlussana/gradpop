"""End-to-end run of the step-0 script against synthetic local files.

The network functions of gradpop.c20crv3.psl are replaced so that every
'URL' is a local file; NCSS then returns the whole synthetic file and the
script cuts the box itself, which exercises the same code path.
"""
import json
import os
import shutil

import numpy as np

from gradpop.c20crv3 import psl, test_access
from synth import era5_and_psl_pair, psl_times, write_era5, write_psl


def _setup(tmp_path, monkeypatch, year=1950, month=7):
    src = tmp_path / "psl"
    hourly, hours, elat, elon, glob, times = era5_and_psl_pair(year, month, True, res=0.5)
    files = {}
    files["apcp"] = src / psl.relpath("apcp", year)
    files["dswrf"] = src / psl.relpath("dswrf", year)
    files["t2m"] = src / psl.relpath("t2m", year)
    files["apcp_spread"] = src / psl.relpath("apcp", year, spread=True)
    for p in files.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    write_psl(files["apcp"], "apcp", times, glob)
    write_psl(files["dswrf"], "dswrf", times, glob * 100)
    write_psl(files["t2m"], "air", times, np.full_like(glob, 280.0), start_labelled=False)
    write_psl(files["apcp_spread"], "apcp", times, glob * 0.1)

    era = tmp_path / "era5"
    for var, fac in (("tp", 1e-3), ("ssrd", 3600.0)):
        p = era / var / f"{year}" / f"era5_sfc_{var}_{year}{month:02d}.nc"
        p.parent.mkdir(parents=True, exist_ok=True)
        write_era5(p, var, hours, hourly * fac, elat, elon)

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
    monkeypatch.setattr(test_access, "FAILS", [])
    return era


def test_end_to_end(tmp_path, monkeypatch, capsys):
    era = _setup(tmp_path, monkeypatch)
    out = tmp_path / "out"
    code = test_access.main(["--months", "1950-07", "--files", "apcp", "dswrf", "t2m",
                             "--era5-root", str(era), "--outdir", str(out)])
    text = capsys.readouterr().out
    assert code == 0, text
    assert "exit code 0" in text
    assert "verdict: start-labelled" in text
    summary = json.load(open(out / "summary.json"))
    methods = {(s["file"], s["method"]) for s in summary}
    assert ("apcp", "ncss1") in methods and ("apcp", "ncss2") in methods
    assert ("apcp", "opendap") in methods and ("apcp", "https") in methods
    assert ("t2m", "https") not in methods            # https only once
    lc = [s for s in summary if s["method"] == "labelcheck"]
    assert {s["file"] for s in lc} == {"apcp", "dswrf"}
    assert all(s["verdict"] == "start" for s in lc)
    assert (out / "nc" / "20crv3_apcp_195007.nc").exists()


def test_missing_era5_is_skipped(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch)
    code = test_access.main(["--months", "1950-07", "--files", "apcp", "--methods", "opendap",
                             "--spread-file", "", "--era5-root", str(tmp_path / "nothing"),
                             "--outdir", str(tmp_path / "out")])
    text = capsys.readouterr().out
    assert code == 0, text
    assert "ERA5 file not found, skipped" in text


def test_failure_reported(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch)
    code = test_access.main(["--months", "1950-07", "--files", "acpcp", "--methods", "opendap",
                             "--spread-file", "", "--outdir", str(tmp_path / "out")])
    text = capsys.readouterr().out
    assert code == 1
    assert "FAILED" in text and "exit code 1" in text
