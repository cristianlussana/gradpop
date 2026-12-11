"""Where gradpop writes scratch and test output.

Rule: never /tmp (on the PPI login nodes it is part of a small root disk
shared by all users). All scratch and test output goes to Lustre.
Override with the environment variable GRADPOP_SCRATCH.
"""
from __future__ import annotations

import os

LUSTRE_USER_ROOT = "/lustre/storeB/project/metkl/klinogrid"
DEFAULT_SCRATCH = os.path.join(LUSTRE_USER_ROOT, "tmp")
ARCHIVE_ROOT = os.path.join(LUSTRE_USER_ROOT, "archive")


def scratch_dir() -> str:
    """Scratch root: $GRADPOP_SCRATCH, else the Lustre default."""
    return os.environ.get("GRADPOP_SCRATCH") or DEFAULT_SCRATCH


def scratch(*parts) -> str:
    return os.path.join(scratch_dir(), *parts)


def is_tmp(path) -> bool:
    """True for paths under /tmp or /var/tmp (refused by the scripts)."""
    p = os.path.realpath(path)
    return any(p == t or p.startswith(t + os.sep) for t in ("/tmp", "/var/tmp"))
