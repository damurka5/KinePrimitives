#!/usr/bin/env bash
# One job on two GPUs, in a fresh directory. Keep scheduler device visibility.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${OUT:-runs/a40_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$(dirname "$root")"
mkdir "$root"
echo "Experiment directory: $root"
if [[ -f SHA256SUMS ]]; then sha256sum -c SHA256SUMS; fi
bash scripts/setup_a40.sh 2>&1 | tee "$root/setup.log"
export PYTHON_BIN="$PWD/.venv-a40/bin/python"
"$PYTHON_BIN" benchmarks/server_model.py 2>&1 | tee "$root/model_preflight.log"
# Run the corrected 64-scene pilot before the GPU smoke test. Full repeats
# its own pilot, physics and no-limiter checks in the new research directory.
OUT="$root/pilot" bash scripts/run_a40.sh pilot
"$PYTHON_BIN" - "$root/pilot/design.json" <<'PY'
import json, sys
from pathlib import Path
if not json.loads(Path(sys.argv[1]).read_text())["gate"]:
    raise SystemExit("Pilot failed the pre-training criteria")
PY
OUT="$root/smoke" bash scripts/run_a40.sh smoke
VLM_REVISION=$("$PYTHON_BIN" - "$root/smoke/vlm.json" <<'PY'
import json, sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())["revision"])
PY
)
export VLM_REVISION
OUT="$root/full" bash scripts/run_a40.sh full
