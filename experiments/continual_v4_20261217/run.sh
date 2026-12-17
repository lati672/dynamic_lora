#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME=/workspace/.hf_home HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
export PYTHONPATH="$(dirname "$PWD")" PYTHONUNBUFFERED=1
dir=experiments/continual_v4_20261217
out=outputs/continual_v4_20261217
case "${1:-}" in
  splits) exec .venv/bin/python "$dir/splits.py" ;;
  preflight) exec .venv/bin/python "$dir/pilot.py" preflight ;;
  gradients) exec .venv/bin/python "$dir/training/gradient_probe.py" ;;
  dev)
    test -f "$out/preflight/end.json"
    if test -e "$out/dev"; then
      echo 'Existing dev directory. Inspect the run before repeating.' >&2
      exit 1
    fi
    .venv/bin/python "$dir/pilot.py" dev 2>&1 | tee -a "$out/dev.log"
    ;;
  *) echo 'Usage: bash run.sh {splits|preflight|gradients|dev}' >&2; exit 2 ;;
esac
