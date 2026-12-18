import os

from gradpop import paths


def test_default_scratch_is_lustre(monkeypatch):
    monkeypatch.delenv("GRADPOP_SCRATCH", raising=False)
    monkeypatch.setenv("USER", "klinogrid")
    assert paths.scratch_dir() == "/lustre/storeB/project/metkl/klinogrid/tmp"
    assert paths.scratch("gradpop_test").startswith("/lustre/")
    assert not paths.is_tmp(paths.scratch("gradpop_test"))


def test_scratch_follows_user(monkeypatch):
    monkeypatch.delenv("GRADPOP_SCRATCH", raising=False)
    monkeypatch.setenv("USER", "senorge2")
    assert paths.scratch_dir() == "/lustre/storeB/project/metkl/senorge2/tmp"
    monkeypatch.setenv("USER", "someone_else")      # unknown user: klinogrid, as before
    assert paths.scratch_dir() == "/lustre/storeB/project/metkl/klinogrid/tmp"


def test_scratch_env_override(monkeypatch):
    monkeypatch.setenv("GRADPOP_SCRATCH", "/some/where")
    assert paths.scratch("x") == os.path.join("/some/where", "x")


def test_era5_archive(monkeypatch):
    monkeypatch.delenv("GRADPOP_ERA5_ARCHIVE", raising=False)
    assert paths.era5_archive() == \
        "/lustre/storeB/project/metkl/senorge2/archive/era5/original_bigeu"
    monkeypatch.setenv("GRADPOP_ERA5_ARCHIVE", "/else/where")
    assert paths.era5_archive() == "/else/where"


def test_20crv3_defaults_unchanged():
    assert paths.ARCHIVE_ROOT == "/lustre/storeB/project/metkl/klinogrid/archive"
    assert paths.DEFAULT_SCRATCH == "/lustre/storeB/project/metkl/klinogrid/tmp"


def test_is_tmp():
    assert paths.is_tmp("/tmp")
    assert paths.is_tmp("/tmp/gradpop_test")
    assert paths.is_tmp("/var/tmp/x")
    assert not paths.is_tmp("/tmpfoo/x")
    assert not paths.is_tmp("/lustre/storeB/project/metkl/klinogrid/tmp/x")
