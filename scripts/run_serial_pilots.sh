#!/usr/bin/env bash
# Parallel CPU MuJoCo pilots. GPU jobs in other sessions retain their devices.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MENAGERIE_ROOT:?Set MENAGERIE_ROOT to the MuJoCo Menagerie checkout}"
py=${PYTHON_BIN:-python3}
if [[ -z ${PYTHON_BIN:-} && -x .venv-a40/bin/python ]]; then py=$PWD/.venv-a40/bin/python; fi
out=${OUT:-runs/serial_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$(dirname "$out")"
mkdir "$out"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
printf 'Run directory: %s\n' "$out"
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' INT TERM
for robot in panda ur5e; do
    "$py" benchmarks/serial_pilot.py --robot "$robot" --out "$out/$robot" \
        --scenes "${ARM_SCENES:-8}" --workers "${ARM_WORKERS:-2}" > "$out/$robot.log" 2>&1 &
    pids+=("$!")
done
status=0
for i in "${!pids[@]}"; do
    wait "${pids[i]}" || status=1
done
tail -n 4 "$out/panda.log" "$out/ur5e.log"
"$py" benchmarks/compare_serial.py "$out"
exit "$status"
