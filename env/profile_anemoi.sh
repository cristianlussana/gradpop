#!/bin/bash
# profile_anemoi.sh -- environment for the Zarr datasets (anemoi-datasets, zarr 3).
# Copy to ~/etc/profile_anemoi.sh (the Zarr job scripts source it there).
# Usage:  source ~/etc/profile_anemoi.sh        (venv: $GRADPOP_ANEMOI_VENV or ~/venvs/anemoi)
VENV=${GRADPOP_ANEMOI_VENV:-${NORA3_ANEMOI_VENV:-$HOME/venvs/anemoi}}
if [ -f "$VENV/bin/activate" ]; then
    . "$VENV/bin/activate"
else
    echo "ERROR: $VENV not found; create it with env/setup_anemoi_venv.sh" >&2
    return 1 2>/dev/null || exit 1
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
umask 002
if [[ $- == *i* ]]; then
    echo "python: $(command -v python3) ($(python3 -V 2>&1))  venv: $VIRTUAL_ENV"
fi
