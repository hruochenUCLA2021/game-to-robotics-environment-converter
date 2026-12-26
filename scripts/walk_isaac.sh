#!/usr/bin/env bash
# Use the caller's own Python environment with Isaac Sim 5.1 already configured.
set -euo pipefail
: "${ISAAC_PYTHON:?Set ISAAC_PYTHON to the absolute path of the Isaac Sim Python interpreter}"
if [[ "$#" -ne 2 || "$ISAAC_PYTHON" != /* || ! -x "$ISAAC_PYTHON" ]]; then
    echo "Usage: scripts/walk_isaac.sh MODEL_DIR NEW_OUTPUT_DIR" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
if [[ -e "$2" ]]; then echo "Choose a new output folder" >&2; exit 2; fi
export PATH="$(dirname "$ISAAC_PYTHON"):$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.work/isaac/cache" XDG_CONFIG_HOME="$PWD/.work/isaac/config" XDG_DATA_HOME="$PWD/.work/isaac/data"
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME"
unset PYTHONPATH VIRTUAL_ENV
"$ISAAC_PYTHON" -u -m research.walk "$1" --backend isaac --out "$2"
"$ISAAC_PYTHON" - "$2/summary.json" <<'PY'
import json, sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_text())["trials"]
if [r["seed"] for r in rows] != list(range(1701, 1711)):
    raise SystemExit("Incomplete Isaac Sim run")
print("Isaac Sim reached", sum(r["status"]=="reached" for r in rows), "/ 10")
PY
