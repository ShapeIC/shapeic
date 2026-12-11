#!/usr/bin/env bash
# Run INSIDE the IIC-OSIC-TOOLS container (no internet needed).
# Creates shapeic-layout/lut_generation/.venv-<env> from the wheelhouse.
#
# usage: envs/install-env.sh <ihp|sky130|gf180> [wheelhouse-dir]
#        default wheelhouse: /foss/designs/.python-wheels
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
env_name=$1
wheelhouse=${2:-/foss/designs/.python-wheels}
venv="$here/../.venv-$env_name"
unset PYTHONPATH  # the container login profile points it at global packages
/usr/bin/python3.12 -m venv --clear "$venv"
"$venv/bin/python" -m pip install -q --no-cache-dir --no-index --no-deps \
    --find-links "$wheelhouse/$env_name" -r "$here/$env_name.lock"
"$venv/bin/python" -m pip check || true
echo "installed $venv"
