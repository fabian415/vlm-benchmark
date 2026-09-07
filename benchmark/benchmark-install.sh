#!/bin/bash
set -o errexit
set -o pipefail


# this script calls sudo itself; running the whole thing as root installs
# uv into /root and leaves the venv owned by root
if (( EUID == 0 )); then
    echo "Do not run this script with sudo. Run it as a normal user." >&2
    exit 1
fi

# install system packages
# python3-venv is required by the huggingface cli installer (ensurepip)
# ffmpeg + unzip are only needed for the video dataset (benchmark-run-vlm.yaml
# plan C): unzip extracts the ShareGPT4Video zips, ffmpeg is what
# prepare-sharegpt4video.py uses to cut every clip down to the same
# seconds/resolution/fps. guidellm's encode_video base64s the file verbatim
# with no resize or frame-sampling options, so unless the clips are trimmed
# up front each request carries a wildly different payload and the concurrency
# levels stop being comparable.
sudo apt update
sudo apt install -y curl jq python3-venv ffmpeg unzip

# install uv
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"
uv self update 2>&1 || true

# create virtual environment and install vllm
uv venv .venv-benchmark --python 3.12 --seed --managed-python
source .venv-benchmark/bin/activate
uv pip install yq guidellm[recommended,vision,plot]
deactivate

# install huggingface cli
if ! command -v hf >/dev/null 2>&1; then
    curl -LsSf https://hf.co/cli/install.sh | bash
fi
hf update 2>&1 || true

