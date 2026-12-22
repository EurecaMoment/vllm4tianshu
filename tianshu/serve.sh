#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
model=${1:?Usage: serve.sh MODEL_VIEW [vLLM arguments...]}
shift
export PYTHONPATH="$root:$here/plugin:$here/compat${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ILU_FORCE_NCCL_COMM=1
export BENCHFORGE_COREX_QSA_DYNAMIC_STABLE_TOPK=${BENCHFORGE_COREX_QSA_DYNAMIC_STABLE_TOPK:-1}
export VLLM_TUNED_CONFIG_FOLDER="$here/moe-configs"
exec python3 -m vllm.entrypoints.cli.main serve "$model" \
    --config "$here/qwen4-35b-a3b.yaml" --no-enable-prefix-caching \
    --no-async-scheduling "$@"
