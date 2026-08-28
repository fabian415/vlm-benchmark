#!/bin/bash
set -o errexit


if (( $# < 1 )); then
    echo
    echo "USAGE:"
    echo "    $(basename $0) MODEL_TAG"
    echo
    echo "EXAMPLE:"
    echo "    $(basename $0) Qwen/Qwen3-0.6B"
    echo
    exit 1
fi

# this script calls sudo itself; running the whole thing as root installs
# uv into /root and leaves the venv owned by root
if (( EUID == 0 )); then
    echo "Do not run this script with sudo. Run it as a normal user." >&2
    exit 1
fi

source .venv-llm-server/bin/activate

# FlashInfer 的 sampling kernel 需要在執行期用 nvcc 即時編譯，但這裡的 torch
# 只帶 CUDA runtime、沒有 CUDA Toolkit，暖機時會失敗。改用 PyTorch 原生 sampler。
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

yaml_config="$(basename "${0%.sh}.yaml")"
vllm serve "$1" "${@:2}" --config "${yaml_config}"

