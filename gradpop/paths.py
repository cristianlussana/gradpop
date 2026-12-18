"""Where gradpop writes scratch, test output and archives.

Rule: never /tmp (on the PPI login nodes it is part of a small root disk
shared by all users). All scratch and test output goes to Lustre.

Datasets belong to different PPI users: 20CRv3 to klinogrid, ERA5 to
senorge2 (archive, CDS key, SGE project). The scratch root follows the user
running the code; override with the environment variable GRADPOP_SCRATCH.
"""
from __future__ import annotations

import getpass
import os

_LUSTRE = "/lustre/storeB/project/metkl"

# Lustre project folder of each PPI user that runs gradpop
LUSTRE_ROOTS = {
    "klinogrid": os.path.join(_LUSTRE, "klinogrid"),
    "senorge2": os.path.join(_LUSTRE, "senorge2"),
}

# klinogrid: 20CRv3 (unchanged defaults)
LUSTRE_USER_ROOT = LUSTRE_ROOTS["klinogrid"]
DEFAULT_SCRATCH = os.path.join(LUSTRE_USER_ROOT, "tmp")
ARCHIVE_ROOT = os.path.join(LUSTRE_USER_ROOT, "archive")

# senorge2: ERA5 (existing archive, layout must not change)
ERA5_ARCHIVE = os.path.join(LUSTRE_ROOTS["senorge2"], "archive", "era5", "original_bigeu")
ERA5_LOG = os.path.join(LUSTRE_ROOTS["senorge2"], "log", "cds_era5")


def current_user() -> str:
    return os.environ.get("USER") or getpass.getuser()


def user_root(user: str | None = None) -> str:
    """Lustre root of `user` (default: the current user); klinogrid if unknown."""
    return LUSTRE_ROOTS.get(user or current_user(), LUSTRE_USER_ROOT)


def scratch_dir() -> str:
    """Scratch root: $GRADPOP_SCRATCH, else <Lustre root of the user>/tmp."""
    return os.environ.get("GRADPOP_SCRATCH") or os.path.join(user_root(), "tmp")


def scratch(*parts) -> str:
    return os.path.join(scratch_dir(), *parts)


def era5_archive() -> str:
    """ERA5 archive root: $GRADPOP_ERA5_ARCHIVE, else the senorge2 archive."""
    return os.environ.get("GRADPOP_ERA5_ARCHIVE") or ERA5_ARCHIVE


def is_tmp(path) -> bool:
    """True for paths under /tmp or /var/tmp (refused by the scripts)."""
    p = os.path.realpath(path)
    return any(p == t or p.startswith(t + os.sep) for t in ("/tmp", "/var/tmp"))
