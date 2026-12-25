#!/usr/bin/env bash
# ROBOT=cdpr|panda|ur5e SPLIT=primary|repeat OUT=... bash scripts/run_compositional.sh MODE
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:-cpu-smoke}
robot=${ROBOT:?Set ROBOT to cdpr, panda or ur5e}
split=${SPLIT:-primary}
out=${OUT:?Choose a unique OUT for the robot and partition}
py=${PYTHON_BIN:-"$PWD/.venv-a40/bin/python"}
workers=${WORKERS:-2}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TOKENIZERS_PARALLELISM=false
export RL_VLA_ROOT=${RL_VLA_ROOT:-"$PWD/../RL_VLA_Bootstrapping"}
if [[ $(uname -s) == Linux ]]; then
    export MUJOCO_GL=${MUJOCO_GL:-egl}
fi
mkdir -p "$out/logs"
out=$(cd "$out" && pwd)
lock="$out/.stage-lock"
mkdir "$lock" || { echo "A study stage already holds $lock" >&2; exit 1; }
trap 'rmdir "$lock"' EXIT

common=(--out "$out" --robot "$robot" --partition "$split" --workers "$workers"
        --batch "${VLM_BATCH:-4}" --torch-threads "${TORCH_THREADS:-2}")
case "$mode" in
    cpu-smoke) common+=(--smoke --device cpu --encode-devices cpu) ;;
    smoke) common+=(--smoke) ;;
    prepare|fit|test|full) ;;
    *) echo 'Modes: cpu-smoke | smoke | prepare | fit | test | full' >&2; exit 2 ;;
esac

stage() {
    "$py" benchmarks/run_compositional.py "$1" "${common[@]}" 2>&1 | tee -a "$out/logs/$1.log"
}

echo "$robot/$split $mode -> $out"
case "$mode" in
    cpu-smoke|smoke|full) stage prepare; stage fit; stage test ;;
    *) stage "$mode" ;;
esac
