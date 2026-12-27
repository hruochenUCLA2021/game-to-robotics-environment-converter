#!/usr/bin/env bash
# Use the caller's own Python environment with Isaac Sim 5.1 already configured.
set -euo pipefail
: "${ISAAC_PYTHON:?Set ISAAC_PYTHON to the absolute path of the Isaac Sim Python interpreter}"
usage() {
    echo "Usage: scripts/walk_isaac.sh MODEL_DIR NEW_OUTPUT_DIR [--visuals] [--policy NAME] [--speed MPS] [--first-seed SEED] [--trials N]" >&2
    exit 2
}
[[ "$#" -ge 2 && "$ISAAC_PYTHON" = /* && -x "$ISAAC_PYTHON" ]] || usage
model="$1"
output="$2"
shift 2
options=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --visuals) options+=("$1"); shift ;;
        --policy|--speed)
            [[ $# -ge 2 ]] || usage
            options+=("$1" "$2")
            shift 2
            ;;
        --first-seed|--trials)
            [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || usage
            options+=("$1" "$2")
            shift 2
            ;;
        *) usage ;;
    esac
done
cd "$(dirname "$0")/.."
if [[ -e "$output" || -L "$output" ]]; then echo "Choose a new output folder" >&2; exit 2; fi
export PATH="$(dirname "$ISAAC_PYTHON"):$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.work/isaac/cache" XDG_CONFIG_HOME="$PWD/.work/isaac/config" XDG_DATA_HOME="$PWD/.work/isaac/data"
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME"
unset PYTHONPATH VIRTUAL_ENV
"$ISAAC_PYTHON" -u -m research.walk "$model" --backend isaac --out "$output" "${options[@]}"
"$ISAAC_PYTHON" - "$output" <<'PY'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
rows = json.loads((out/"summary.json").read_text())["trials"]
receipt = json.loads((out/"input.json").read_text())
seed = receipt["first_seed"]
n = receipt["requested_trials"]
if [r["seed"] for r in rows] != list(range(seed, seed+n)):
    raise SystemExit("Incomplete Isaac Sim run")
print("Isaac Sim reached", sum(r["status"]=="reached" for r in rows), "/", n)
PY
