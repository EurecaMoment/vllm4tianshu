#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export COREX_HOME=${COREX_HOME:-/usr/local/corex}
export TORCH_CUDA_ARCH_LIST=ivcore11
cmake -S "$here/plugin" -B "$here/build" -G Ninja \
    -DCMAKE_CUDA_ARCHITECTURES=ivcore11 \
    -DPython_EXECUTABLE="$(command -v python3)" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$here/plugin/vllm_iluvatar"
cmake --build "$here/build" --parallel "${BUILD_JOBS:-4}"
