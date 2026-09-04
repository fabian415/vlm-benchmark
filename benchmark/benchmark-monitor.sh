#!/bin/bash
# 每隔固定秒數取樣一次系統資源，以 CSV 追加寫出，給 benchmark-summary.py 對時間切窗用。
#
# 取樣內容（一列一次取樣）：
#   cpu_util_pct   整機 CPU 使用率，兩次 /proc/stat 差分算出
#   gpu_util_pct   GPU 使用率，多顆 GPU 取平均
#   dram_used_gb   系統記憶體用量 (MemTotal - MemAvailable)
#   vram_used_gb   顯示記憶體用量，多顆 GPU 相加
#   gpu_power_w    GPU 功耗，多顆 GPU 相加
#
# USAGE:
#     benchmark-monitor.sh [-i SECONDS] [-g GPU_INDEX] [-s SSH_HOST] [OUTPUT_CSV]
#
# EXAMPLE:
#     1. 本機取樣寫檔：              benchmark-monitor.sh -i 2 results/system-monitor.csv
#     2. 只看第 0、1 顆 GPU：        benchmark-monitor.sh -g 0,1 out.csv
#     3. GPU 在別台機器（跑 vLLM）：  benchmark-monitor.sh -s user@gpu-host out.csv
#     4. 印到 stdout：               benchmark-monitor.sh -
#
# 停止方式：直接 kill 這個 process（TERM/INT 都會乾淨收尾），資料是逐列 append，
# 中途被砍也不會掉整份。

set -o errexit

interval=2
gpu_index=""
ssh_host=""

usage() {
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-1}"
}

while getopts ":i:g:s:h" opt; do
    case "${opt}" in
        i) interval="${OPTARG}" ;;
        g) gpu_index="${OPTARG}" ;;
        s) ssh_host="${OPTARG}" ;;
        h) usage 0 ;;
        *) usage ;;
    esac
done
shift $((OPTIND - 1))

output="${1:--}"

if ! [[ "${interval}" =~ ^[0-9]+$ ]] || (( interval < 1 )); then
    echo "Interval must be a positive integer (seconds): ${interval}" >&2
    exit 1
fi

# GPU 通常在跑 vLLM 的那台機器上，而 benchmark client 可能是另一台。
# -s 就把「這支腳本自己」餵給遠端的 bash 執行，取樣結果沿著 ssh 的 stdout 流回本機寫檔，
# 遠端不需要事先部署任何東西。
if [[ -n "${ssh_host}" ]]; then
    remote_args=(-i "${interval}")
    if [[ -n "${gpu_index}" ]]; then
        remote_args+=(-g "${gpu_index}")
    fi
    if [[ "${output}" == "-" ]]; then
        exec ssh "${ssh_host}" bash -s -- "${remote_args[@]}" - < "$0"
    fi
    exec ssh "${ssh_host}" bash -s -- "${remote_args[@]}" - < "$0" >> "${output}"
fi

# 之後所有輸出都走 stdout，寫檔的情況先把 stdout 導到檔案（append，不覆蓋既有取樣）。
if [[ "${output}" != "-" ]]; then
    mkdir -p "$(dirname "${output}")"
    exec >> "${output}"
fi

header="timestamp,datetime,cpu_util_pct,gpu_util_pct,dram_used_gb,vram_used_gb,gpu_power_w"
if [[ "${output}" == "-" || ! -s "${output}" ]]; then
    printf '%s\n' "${header}"
fi

# /proc/stat 第一列是全機加總；idle 要含 iowait，否則等 I/O 的時間會被算成忙碌。
read_cpu_jiffies() {
    awk '$1 == "cpu" { idle = $5 + $6; total = 0; for (i = 2; i <= NF; i++) total += $i; print total, idle; exit }' /proc/stat
}

read_dram_gb() {
    awk '/^MemTotal:/ { t = $2 } /^MemAvailable:/ { a = $2 } END { if (t > 0) printf "%.2f", (t - a) / 1048576 }' /proc/meminfo
}

# 多顆 GPU：使用率取平均（代表整體忙碌程度），記憶體與功耗相加（代表整機用量）。
# 取不到 nvidia-smi 或欄位是 [N/A] 時就留空，summary 端會自動略過。
read_gpu() {
    local query
    query="$(nvidia-smi ${gpu_index:+-i "${gpu_index}"} \
        --query-gpu=utilization.gpu,memory.used,power.draw \
        --format=csv,noheader,nounits 2>/dev/null || true)"
    printf '%s' "${query}" | awk -F' *, *' '
        function num(v) { return (v ~ /^-?[0-9]+(\.[0-9]+)?$/) }
        { if (num($1)) { u += $1; nu++ }
          if (num($2)) { m += $2; nm++ }
          if (num($3)) { p += $3; np++ } }
        END {
            if (nu) printf "%.1f", u / nu; printf ","
            if (nm) printf "%.2f", m / 1024; printf ","
            if (np) printf "%.1f", p
            printf "\n"
        }'
}

trap 'exit 0' INT TERM

read -r prev_total prev_idle < <(read_cpu_jiffies)
next="$(date +%s)"

while :; do
    # 對齊到固定節拍再取樣，取樣本身花掉的時間（nvidia-smi 大約幾十 ms）不會累積成漂移；
    # 真的落後超過一拍時（例如 nvidia-smi 卡住）直接重新對齊，不補打過去的節拍，
    # 免得連著吐出好幾列同一秒的取樣。
    next=$((next + interval))
    now="$(date +%s)"
    if (( next <= now )); then
        next=$((now + interval))
    fi
    sleep $((next - now))

    read -r total idle < <(read_cpu_jiffies)
    cpu="$(awk -v t="${total}" -v i="${idle}" -v pt="${prev_total}" -v pi="${prev_idle}" \
        'BEGIN { dt = t - pt; if (dt > 0) printf "%.1f", 100 * (1 - (i - pi) / dt) }')"
    prev_total="${total}"
    prev_idle="${idle}"

    # read_gpu 回傳 "util,vram,power"，拆開後才能照 CSV 的欄位順序寫。
    IFS=',' read -r gpu_util vram power <<< "$(read_gpu)"

    stamp="$(date +%s)"
    printf '%s,%s,%s,%s,%s,%s,%s\n' \
        "${stamp}" "$(date -d "@${stamp}" '+%Y-%m-%d %H:%M:%S')" \
        "${cpu}" "${gpu_util}" "$(read_dram_gb)" "${vram}" "${power}"
done
