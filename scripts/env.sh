#!/usr/bin/env bash
# Source this file from the repository root in the converter environment.
_grec_project_path="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$_grec_project_path${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$_grec_project_path/.work/mpl"
unset _grec_project_path
