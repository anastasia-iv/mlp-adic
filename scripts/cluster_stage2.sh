#!/usr/bin/env bash
set -euo pipefail
# This launcher never runs a whole grid automatically. Run ONE approved stage.
# Physical GPU 1 becomes logical cuda:0 inside this process.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONHASHSEED=0
if [[ $# -lt 1 ]]; then
    echo 'Usage: bash scripts/cluster_stage2.sh CONFIG [--certificate PATH] [other run_stage2 flags]' >&2
    exit 2
fi
stage_config="$1"
shift
exec python scripts/run_stage2.py --config "$stage_config" --device cuda:0 "$@"
