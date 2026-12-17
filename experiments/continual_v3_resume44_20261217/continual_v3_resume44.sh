#!/bin/bash
set -eo pipefail
. /opt/supervisor-scripts/utils/logging.sh
. /opt/supervisor-scripts/utils/environment.sh
cd /workspace/dynamic_lora
export PYTHONPATH=/workspace PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
exec /usr/bin/timeout --signal=TERM --kill-after=45s 38400 .venv/bin/python experiments/continual_v3_resume44_20261217/resume.py
