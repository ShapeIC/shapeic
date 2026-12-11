#!/usr/bin/env bash
# Run on a host WITH internet access. Fills a wheelhouse that the offline
# IIC-OSIC-TOOLS container installs from (see install-env.sh).
#
# usage: envs/download-wheels.sh <wheelhouse-dir> [ihp|sky130|gf180 ...]
# needs: python3 with pip, uv (only for building sdists and the IHP fork)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
wheelhouse=$(mkdir -p "$1" && cd "$1" && pwd)
shift
if [ $# -gt 0 ]; then envs=("$@"); else envs=(ihp sky130 gf180); fi

# Target the container interpreter (CPython 3.12, glibc 2.39, x86_64).
platform=(--python-version 3.12 --implementation cp --abi cp312 --platform linux_x86_64)
for minor in $(seq 5 39); do platform+=(--platform "manylinux_2_${minor}_x86_64"); done
platform+=(--platform manylinux2014_x86_64 --platform manylinux2010_x86_64 --platform manylinux1_x86_64)

for env in "${envs[@]}"; do
    dest="$wheelhouse/$env"
    mkdir -p "$dest"
    # The IHP fork is built locally below; never take ihp-gdsfactory from PyPI.
    grep -v '^ihp-gdsfactory==' "$here/$env.lock" > "$dest.requirements.tmp"
    python3 -m pip download -q --no-deps --prefer-binary "${platform[@]}" \
        -r "$dest.requirements.tmp" -d "$dest"
    rm "$dest.requirements.tmp"
    # Packages without a wheel arrive as sdists: build pure-Python wheels.
    for sdist in "$dest"/*.tar.gz; do
        [ -e "$sdist" ] || continue
        uv build -q --wheel --out-dir "$dest" "$sdist"
        rm "$sdist"
    done
done

if printf '%s\n' "${envs[@]}" | grep -qx ihp; then
    fork="$repo/shapeic-cellkit/IHP"
    if [ -n "$(git -C "$fork" status --porcelain)" ]; then
        echo "warning: $fork has uncommitted changes; the wheel will include them" >&2
    fi
    rm -f "$wheelhouse/ihp"/ihp_gdsfactory-*.whl
    uv build -q --wheel --out-dir "$wheelhouse/ihp" "$fork"
    git -C "$fork" rev-parse HEAD > "$wheelhouse/ihp/IHP-FORK-COMMIT"
fi
echo "wheelhouse ready: $wheelhouse"
