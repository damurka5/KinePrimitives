#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON_BIN:-python3}
"$py" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Use Python 3.10–3.12"'
if [[ ! -x .venv-a40/bin/python ]]; then
    "$py" -m venv .venv-a40
fi
v=.venv-a40/bin/python
"$v" -m pip install --upgrade pip
"$v" -m pip install --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}" torch==2.7.1 torchvision==0.22.1
"$v" -m pip install -r scripts/requirements-a40.txt
"$v" -m pip check
"$v" -c 'import torch,mujoco; from transformers import AutoProcessor,AutoModelForImageTextToText; print(torch.__version__, mujoco.__version__, torch.cuda.device_count(), "visible GPUs")'
