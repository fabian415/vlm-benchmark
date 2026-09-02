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

# 從 yaml 讀 json 輸出路徑；沒有 yq 時退回慣例的 results/。
json_path="$(yq -r '.spec.outputs[] | select(.kind == "json") | .path' "${yaml_config}" 2>/dev/null || true)"
result_dir="$([[ -n "${json_path}" && "${json_path}" != "null" ]] && dirname "${json_path}" || echo results)"

# guidellm 的輸出路徑寫死在 yaml 裡，連續跑好幾輪會互相覆蓋。
# 這裡用一個時間標記當界線：跑完後只把「比它新」的檔案搬進 results/<timestamp>/，
# 既有的 summary.csv 與先前幾輪的資料夾都原封不動留在 results/ 底下。
timestamp="$(date +%Y%m%d-%H%M%S)"
run_dir="${result_dir}/${timestamp}"
mkdir -p "${run_dir}"
marker="$(mktemp)"
# 中途失敗時把空的時間戳資料夾收掉（rmdir 只刪得掉空目錄，有結果就會留著）。
trap 'rm -f "${marker}"; rmdir "${run_dir}" 2>/dev/null || true' EXIT

guidellm run --config "${yaml_config}" "${@:2}"

find "${result_dir}" -maxdepth 1 -type f -newer "${marker}" ! -name summary.csv \
    -exec mv -t "${run_dir}/" {} +

# guidellm 自己的 CSV 是兩層表頭、上百欄，另外整理一份一列一個併發等級的摘要，
# 並以 Timestamp 欄位標記這一輪，append 到共用的 summary.csv。
python "$(dirname "$0")/benchmark-summary.py" "${run_dir}" \
    --timestamp "${timestamp}" --append -o "${result_dir}/summary.csv"

