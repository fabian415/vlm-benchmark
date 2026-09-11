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

# 資源監控：跟 benchmark 同步取樣 CPU / GPU / dRAM / vRAM / 功耗，寫在這一輪的資料夾裡。
# GPU 若在另一台機器（跑 vLLM 的那台），設 MONITOR_SSH=user@gpu-host 就會改成遠端取樣。
monitor_script="$(dirname "$0")/benchmark-monitor.sh"
monitor_csv="${run_dir}/system-monitor.csv"
monitor_pid=""

stop_monitor() {
    [[ -n "${monitor_pid}" ]] || return 0
    # 遠端取樣時本地砍掉的是 ssh，遠端那圈迴圈會在下一次寫入時因 SIGPIPE 跟著結束。
    kill "${monitor_pid}" 2>/dev/null || true
    wait "${monitor_pid}" 2>/dev/null || true
    monitor_pid=""
}

# 中途失敗時把空的時間戳資料夾收掉（rmdir 只刪得掉空目錄，有結果就會留著）。
trap 'stop_monitor; rm -f "${marker}"; rmdir "${run_dir}" 2>/dev/null || true' EXIT

if [[ -f "${monitor_script}" ]]; then
    # 用 bash 明確叫起來，clone 後執行權限沒帶到也照樣跑得動。
    bash "${monitor_script}" -i "${MONITOR_INTERVAL:-2}" ${MONITOR_SSH:+-s "${MONITOR_SSH}"} "${monitor_csv}" &
    monitor_pid=$!
else
    echo "Monitor script not found, skipping resource sampling: ${monitor_script}" >&2
fi

guidellm run --config "${yaml_config}" "${@:2}"

# 先停取樣再整理，summary 才讀得到完整的一份 CSV。
stop_monitor

find "${result_dir}" -maxdepth 1 -type f -newer "${marker}" ! -name summary.csv \
    -exec mv -t "${run_dir}/" {} +

# guidellm 自己的 CSV 是兩層表頭、上百欄，另外整理一份一列一個併發等級的摘要，
# 並以 Timestamp 欄位標記這一輪，append 到共用的 summary.csv。
# 有給 GOODPUT 門檻（語法比照 vllm bench serve 的 --goodput，例如
# GOODPUT="ttft:2000 tpot:100" ./benchmark-run.sh VLM）就順便算 goodput 欄位；
# 沒帶這個變數就跳過，goodput 那幾欄留空，其餘欄位跟以前一樣。
goodput_args=()
[[ -n "${GOODPUT:-}" ]] && goodput_args=(--goodput "${GOODPUT}")
python "$(dirname "$0")/benchmark-summary.py" "${run_dir}" \
    --timestamp "${timestamp}" --append -o "${result_dir}/summary.csv" "${goodput_args[@]}"

