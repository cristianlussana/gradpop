#!/bin/bash
# Python environment for the Zarr datasets (gradpop.post.zarr, anemoi-datasets).
# zarr 3 needs Python >= 3.12; the module Python of PPI (3.10) is too old, so this
# creates a separate virtual environment with uv (https://docs.astral.sh/uv/), which
# also downloads the Python interpreter. Same as NORA3_postproc env/setup_anemoi_venv.sh.
#
#   env/setup_anemoi_venv.sh [venv path]        default: ~/venvs/anemoi
#   cp env/profile_anemoi.sh ~/etc/profile_anemoi.sh
#
# uv, if missing:  curl -LsSf https://astral.sh/uv/install.sh | sh   (installs to ~/.local/bin)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
VENV=${1:-$HOME/venvs/anemoi}
PY=${GRADPOP_ANEMOI_PYTHON:-3.13}

command -v uv >/dev/null || export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || { echo "ERROR: uv not found (see the header of this script)"; exit 1; }

uv venv --python "$PY" "$VENV"
uv pip install --python "$VENV/bin/python" -r "$REPO/env/requirements-anemoi.txt"
"$VENV/bin/python" -c "import anemoi.datasets, zarr, sys; print('python', sys.version.split()[0], \
'anemoi-datasets', anemoi.datasets.__version__, 'zarr', zarr.__version__)"
echo "venv ready: $VENV  (source env/profile_anemoi.sh, or ~/etc/profile_anemoi.sh)"
