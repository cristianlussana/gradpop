import os

from gradpop import paths


def test_default_scratch_is_lustre(monkeypatch):
    monkeypatch.delenv("GRADPOP_SCRATCH", raising=False)
    assert paths.scratch_dir() == "/lustre/storeB/project/metkl/klinogrid/tmp"
    assert paths.scratch("gradpop_test").startswith("/lustre/")
    assert not paths.is_tmp(paths.scratch("gradpop_test"))


def test_scratch_env_override(monkeypatch):
    monkeypatch.setenv("GRADPOP_SCRATCH", "/some/where")
    assert paths.scratch("x") == os.path.join("/some/where", "x")


def test_is_tmp():
    assert paths.is_tmp("/tmp")
    assert paths.is_tmp("/tmp/gradpop_test")
    assert paths.is_tmp("/var/tmp/x")
    assert not paths.is_tmp("/tmpfoo/x")
    assert not paths.is_tmp("/lustre/storeB/project/metkl/klinogrid/tmp/x")
