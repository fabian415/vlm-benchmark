#!/bin/bash
set -o errexit


if (( $# != 1 )); then
    echo
    echo "USAGE:"
    echo "    $(basename $0) LLM|VLM"
    echo
    echo "EXAMPLE:"
    echo "    1. To benchmark LLM, run: $(basename $0) LLM"
    echo "    2. To benchmark VLM, run: $(basename $0) VLM"
    echo
    exit 1
fi


yaml_config="$(basename "${0%.sh}-${1,,}.yaml")"
if [[ ! -f "${yaml_config}" ]]; then
    echo "Config file not found: ${yaml_config}"
    exit 1
fi

#model="$(yq -r '.backend.model' "${yaml_config}")"

source .venv-benchmark/bin/activate
guidellm run --config "${yaml_config}" "${@:2}"

# guidellm 自己的 CSV 是兩層表頭、上百欄，另外整理一份一列一個併發等級的摘要。
# 從 yaml 讀 json 輸出路徑；沒有 yq 時退回慣例的 results/。
json_path="$(yq -r '.spec.outputs[] | select(.kind == "json") | .path' "${yaml_config}" 2>/dev/null || true)"
result_dir="$([[ -n "${json_path}" && "${json_path}" != "null" ]] && dirname "${json_path}" || echo results)"
python "$(dirname "$0")/benchmark-summary.py" "${result_dir}" -o "${result_dir}/summary.csv"

