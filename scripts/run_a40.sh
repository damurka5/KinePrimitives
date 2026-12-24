#!/usr/bin/env bash
# Usage: RL_VLA_ROOT=/path/to/RL_VLA_Bootstrapping bash scripts/run_a40.sh smoke
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-smoke}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z ${RL_VLA_ROOT:-} && ! -d ../RL_VLA_Bootstrapping && -d reference ]]; then
    export RL_VLA_ROOT=$PWD/reference
fi
export RL_VLA_ROOT="${RL_VLA_ROOT:-$PWD/../RL_VLA_Bootstrapping}"
py=${PYTHON_BIN:-python3}
if [[ -z ${PYTHON_BIN:-} && -x .venv-a40/bin/python ]]; then py=$PWD/.venv-a40/bin/python; fi
workers=${WORKERS:-6}
out=${OUT:-runs/${mode}_$(date +%Y%m%d_%H%M%S)}
gpu0=cpu
gpu1=cpu
with_p=0
case "$mode" in
    cpu-smoke|pilot|audit|physics|sensitivity) ;;
    smoke|full)
        export MUJOCO_GL=${MUJOCO_GL:-egl}
        gpu0=cuda:0
        gpu1=cuda:1
        with_p=1
        ;;
    *) echo "Modes: audit | physics | pilot | sensitivity | cpu-smoke | smoke | full" >&2; exit 2 ;;
esac
if [[ -e "$out" ]]; then echo "Choose a fresh OUT. Refusing to overwrite $out" >&2; exit 2; fi
mkdir -p "$out"
echo "Run directory: $out"
run_experiment() {
planner_pid=""
cleanup() {
    rc=$?
    if [[ -n $planner_pid ]]; then kill "$planner_pid" 2>/dev/null || true; fi
    if [[ $rc -ne 0 ]]; then echo "FAILED ($rc). Check $out/run.log and stage logs."; fi
}
trap cleanup EXIT
"$py" -m pip freeze > "$out/environment.txt"
if [[ -f SOURCE.json ]]; then
    cp SOURCE.json "$out/source.json"
fi
git rev-parse HEAD > "$out/revision.txt" 2>/dev/null || "$py" -c '
import json
from pathlib import Path
p = Path("SOURCE.json")
print((json.loads(p.read_text()).get("commit") if p.exists() else None) or "standalone bundle")
' > "$out/revision.txt"
{
    uname -a
    df -h "$out"
    if command -v lscpu >/dev/null; then lscpu; fi
    if command -v free >/dev/null; then free -h; fi
    if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
    if command -v nvcc >/dev/null; then nvcc --version; fi
} > "$out/hardware.txt" 2>&1
"$py" - "$out" "$mode" "$with_p" <<'PY'
import json, sys, hashlib
from pathlib import Path
import mujoco as mj
from reference_rig import audit, reference_dir
from server_data import write
out = Path(sys.argv[1])
report = audit()
write(out/"audit.json",report)
print("MuJoCo",mj.__version__,"reference",reference_dir())
print(json.dumps(report,indent=2))
expected = Path("results/reference64/physics.json")
if expected.exists() and report["files"] != json.loads(expected.read_text())["files"]:
    raise SystemExit("Reference differs from the audited assets. Review the XML and mesh before running.")
if mj.__version__ != "3.2.4":
    raise SystemExit("Use the validated MuJoCo 3.2.4 environment")
code = sorted(Path("benchmarks").glob("*.py")) + [Path("scripts/run_a40.sh")]
write(out/"code.json",{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in code})
if int(sys.argv[3]):
    import torch
    if torch.cuda.device_count()<2:
        raise SystemExit("Expose two CUDA GPUs to this job via the scheduler or CUDA_VISIBLE_DEVICES")
    for i in range(2):
        print(torch.cuda.get_device_properties(i))
        if not torch.cuda.get_device_capability(i)[0] >= 8:
            raise SystemExit("BF16-capable GPUs required")
PY
if [[ $with_p == 1 ]]; then
    "$py" benchmarks/server_model.py
fi
export CDPR_XML
CDPR_XML=$("$py" -c 'from reference_rig import reference_dir; print(reference_dir()/"cdpr.xml")')
"$py" -m unittest discover -s benchmarks -v
if [[ $mode == audit ]]; then exit 0; fi
if [[ $mode == physics ]]; then
    "$py" benchmarks/audit_cdpr.py --out "$out/physics"
    exit 0
fi
if [[ $mode == sensitivity ]]; then
    "$py" benchmarks/pilot_sensitivity.py --out "$out/sensitivity" --workers "$workers"
    exit 0
fi
smoke=()
design=64; atoms=2000; check=250; train=400; val=60; test=250
if [[ $mode == *smoke ]]; then
    smoke=(--smoke)
    design=2; atoms=100; check=10; train=4; val=2; test=2
fi
generate_bank() {
    "$py" benchmarks/server_data.py "$1" --count "$2" --out "$out" --workers "$workers" ${smoke[@]+"${smoke[@]}"}
}
train_head() {
    "$py" benchmarks/server_train.py "$@" --out "$out" ${smoke[@]+"${smoke[@]}"}
}
generate_bank design "$design"
if [[ $mode == pilot ]]; then exit 0; fi
if [[ $mode == full ]]; then
    "$py" - "$out/design.json" <<'PY'
import json,sys
if not json.load(open(sys.argv[1]))["gate"]:
    raise SystemExit("Pilot failed the pre-training criteria. Inspect design.json before proceeding.")
PY
    "$py" benchmarks/audit_cdpr.py --out "$out/physics" --pilot-physics "$out/design_physics.json"
    "$py" benchmarks/pilot_sensitivity.py --out "$out/sensitivity" --workers "$workers" --regime no_limiter
fi
if [[ $with_p == 1 ]]; then
    echo "SmolVLM features on GPU 0 and GPU 1, see $out/planner.log"
    "$py" benchmarks/server_planner.py --out "$out" --device "$gpu0" --encode-devices "$gpu0" "$gpu1" \
        --batch "${VLM_BATCH:-8}" ${smoke[@]+"${smoke[@]}"} > "$out/planner.log" 2>&1 &
    planner_pid=$!
fi
generate_bank atoms "$atoms"
train_head executor --device "$gpu1"
generate_bank check "$check"
if [[ -n $planner_pid ]]; then
    wait "$planner_pid" || { tail -50 "$out/planner.log"; exit 1; }
    planner_pid=""
fi
generate_bank train "$train"
generate_bank val "$val"
train_head rank --device "$gpu0" --shard 0 > "$out/rank_0.log" 2>&1 &
rank_pid=$!
train_head rank --device "$gpu1" --shard 1 > "$out/rank_1.log" 2>&1 &
rank_pid2=$!
rc=0
wait "$rank_pid" || rc=1
wait "$rank_pid2" || rc=1
if [[ $rc != 0 ]]; then tail -40 "$out"/rank_*.log; exit 1; fi
train_head evaluate --split val --device cpu
"$py" - "$out" <<'PY'
import hashlib, json, sys
from pathlib import Path
out = Path(sys.argv[1])
files = sorted(out.glob("P_*.pt")) + sorted(out.glob("R_*.pt")) + [out/"executor.npz"]
files += [out/name for name in ("physics.json", "design.json", "train_scenes.json", "val_scenes.json", "vlm.json")
          if (out/name).exists()]
files += [Path("EXPERIMENT_PROTOCOL.md")]
(out/"frozen.json").write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, indent=2)+"\n")
PY
if [[ $with_p == 1 ]]; then
    "$py" benchmarks/server_planner.py --stage test --out "$out" --device "$gpu0" \
        --encode-devices "$gpu0" "$gpu1" --batch "${VLM_BATCH:-8}" ${smoke[@]+"${smoke[@]}"} \
        > "$out/planner_test.log" 2>&1 || { tail -50 "$out/planner_test.log"; exit 1; }
fi
generate_bank test "$test"
if [[ $with_p == 1 ]]; then
    train_head evaluate --with-p --device "$gpu0"
else
    train_head evaluate --device cpu
fi
echo "Completed $mode. Report: $out/report.json"
}
run_experiment 2>&1 | tee "$out/run.log"
