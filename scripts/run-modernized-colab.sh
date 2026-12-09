#!/usr/bin/env bash
# Relaunch once after a fatal CUDA error. Committed windows survive the restart.
set -uo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RECAST_PYTHON="${RECAST_V2_PYTHON:-/content/recast-venv/bin/python}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT/src${PYTHONPATH:+:$PYTHONPATH}"
"$RECAST_PYTHON" -m recast_kit.cli modernize run "$@"
code=$?
if [[ "$code" -eq 75 ]]; then
  exec "$RECAST_PYTHON" -m recast_kit.cli modernize run "$@"
fi
exit "$code"
