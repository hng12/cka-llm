#!/bin/bash
# Build the OLMES evaluation environment from envs/olmes/uv.lock and pack it into
# envs/olmes/venv-olmes.tar. The project NFS creates files at ~2.5/s, so the
# ~47k-file venv is built on node-local disk and shipped as one file;
# envs/olmes/activate.sh unpacks it per node.
#
#   bash envs/olmes/build.sh          (~3 min; needs network)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
deactivate 2>/dev/null || true

OLMES_REV=$(sed -n 's/^ai2-olmes = .*rev = "\([0-9a-f]\{40\}\)".*/\1/p' "$HERE/pyproject.toml")
WORK=/tmp/$USER/olmes-build
VENV=/tmp/$USER/venv-olmes   # build location only; activate.sh unpacks elsewhere
rm -rf "$WORK" "$VENV"
mkdir -p "$WORK"
cp "$HERE/pyproject.toml" "$HERE/uv.lock" "$WORK/"

export UV_CACHE_DIR=/tmp/$USER/uv-cache UV_PROJECT_ENVIRONMENT="$VENV"
uv venv --relocatable --python 3.12 "$VENV"
uv sync --project "$WORK" --frozen

# The ai2-olmes wheel omits task data files (e.g. AGIEval's jsonl) that OLMES's
# documented editable install from a clone provides; add them from the same commit.
git clone -q --filter=blob:none https://github.com/allenai/olmes "$WORK/olmes"
git -C "$WORK/olmes" checkout -q "$OLMES_REV"
cp -rn "$WORK/olmes/oe_eval/." "$VENV/lib/python3.12/site-packages/oe_eval/"

tar -cf "$HERE/venv-olmes.tar.partial" -C "$(dirname "$VENV")" "$(basename "$VENV")"
mv "$HERE/venv-olmes.tar.partial" "$HERE/venv-olmes.tar"
echo "built $HERE/venv-olmes.tar (olmes $OLMES_REV)"
