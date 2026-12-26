#!/usr/bin/env bash
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
export XDG_CONFIG_HOME="$R/.work/config" XDG_CACHE_HOME="$R/.work/cache" XDG_DATA_HOME="$R/.work/data"
mkdir -p "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$XDG_DATA_HOME"
exec "${GODOT_BIN:-$R/.tools/godot/Godot_v4.7-stable_linux.x86_64}" --headless --audio-driver Dummy "$@"
