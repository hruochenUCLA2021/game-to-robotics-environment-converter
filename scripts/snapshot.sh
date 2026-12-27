#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$3"
exec "$root/scripts/godot.sh" --path "$1" --script "$root/grec/extract.gd" -- "$2" "$(realpath "$3")" "${4:-0}" "${5:-}" "${6:-}"
