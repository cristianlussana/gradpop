"""Repo-root conftest: makes the package importable for pytest (no install
needed) and keeps pytest's temporary files off /tmp.

On PPI (when /lustre/storeB/project/metkl/klinogrid exists, or when
GRADPOP_SCRATCH is set) pytest's base temp folder is
<scratch>/pytest_gradpop, unless --basetemp is given on the command line.
Note: pytest empties its base temp folder at the start of every run.
Elsewhere (laptop, CI) pytest's default is kept.
"""
import os

from gradpop import paths


def pytest_configure(config):
    if config.option.basetemp:
        return
    if os.environ.get("GRADPOP_SCRATCH") or os.path.isdir(paths.LUSTRE_USER_ROOT):
        base = paths.scratch("pytest_gradpop")
        os.makedirs(os.path.dirname(base), exist_ok=True)
        config.option.basetemp = base
