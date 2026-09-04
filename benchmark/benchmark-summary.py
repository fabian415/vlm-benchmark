#!/usr/bin/env python3
"""Summarise guidellm result folders into one comparable CSV.

guidellm 自己輸出的 vlm.csv 有兩層表頭、上百個欄位，不適合直接拿來比較。
這支腳本改讀同一輪的 vlm.json（結構化、欄位穩定），每個併發等級輸出一列。

同一輪如果有 benchmark-monitor.sh 的取樣檔（結果資料夾裡的 system-monitor.csv），
會依每個併發等級的起訖時間切窗，把 CPU / GPU / dRAM / vRAM / 功耗的平均值與最大值一起寫進去。

USAGE:
    benchmark-summary.py results
    benchmark-summary.py vlm-results-v2 vlm-results-v3 -o compare.csv
    benchmark-summary.py results/20260902-153045 -t 20260902-153045 --append -o results/summary.csv
"""

import argparse
import csv
import json
import os
import sys

# 每列的欄位順序；前五欄是識別用，其餘是要比較的指標。
# Timestamp 標記這列來自哪一輪 benchmark，多輪 append 進同一份 summary.csv 時用來分辨。
COLUMNS = [
    "Timestamp",
    "Run",
    "Model",
    "Strategy",
    "Concurrency",
    "Successful requests",
    "Errored requests",
    "Benchmark duration (s)",
    "Total input tokens",
    "Total generated tokens",
    "Request throughput (req/s)",
    "Output token throughput (tok/s)",
    "Total token throughput (tok/s)",
    "Mean TTFT (ms)",
    "Median TTFT (ms)",
    "P90 TTFT (ms)",
    "P99 TTFT (ms)",
    "Mean TPOT (ms)",
    "Median TPOT (ms)",
    "P90 TPOT (ms)",
    "P99 TPOT (ms)",
    "Mean ITL (ms)",
    "Median ITL (ms)",
    "P90 ITL (ms)",
    "P99 ITL (ms)",
    "Median E2EL Latency (ms)",
]

# 資源監控欄位：benchmark-monitor.sh 取樣的 CSV 欄名 -> summary 裡的顯示名。
# 每個指標各出 Avg / Max 兩欄，接在原本的欄位後面。
MONITOR_METRICS = [
    ("cpu_util_pct", "CPU Usage (%)"),
    ("gpu_util_pct", "GPU Usage (%)"),
    ("dram_used_gb", "dRAM Usage (GB)"),
    ("vram_used_gb", "vRAM Usage (GB)"),
    ("gpu_power_w", "GPU Power comp. (W)"),
]
MONITOR_COLUMNS = [f"{agg} {label}" for _, label in MONITOR_METRICS for agg in ("Avg", "Max")]
MONITOR_FILENAME = "system-monitor.csv"

COLUMNS += MONITOR_COLUMNS

# 文字區塊裡要印出來的欄位（識別欄不印，改放在標題列）。
TEXT_THROUGHPUT = COLUMNS[5:13]
TEXT_LATENCY = COLUMNS[13:26]
TEXT_RESOURCE = MONITOR_COLUMNS


def find_result_files(path):
    """把使用者給的路徑展開成一串 guidellm JSON 檔。"""
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        sys.exit(f"Path not found: {path}")
    files = sorted(
        os.path.join(path, name)
        for name in os.listdir(path)
        if name.endswith(".json")
    )
    if not files:
        sys.exit(f"No .json result file under: {path}")
    return files


def load_monitor(path):
    """讀 benchmark-monitor.sh 的取樣 CSV，回傳依時間排序的 [(epoch, {欄位: 值})]。"""
    if not path or not os.path.isfile(path):
        return []
    samples = []
    with open(path, newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            try:
                moment = float(record.get("timestamp", ""))
            except (TypeError, ValueError):
                continue  # 中途被砍時最後一列可能是半行，跳過就好。
            values = {}
            for key, _ in MONITOR_METRICS:
                try:
                    values[key] = float((record.get(key) or "").strip())
                except ValueError:
                    pass  # 取不到的指標（沒有 nvidia-smi、功耗回報 [N/A]）留空。
            samples.append((moment, values))
    samples.sort(key=lambda item: item[0])
    return samples


def monitor_stats(samples, start, end):
    """取 [start, end] 這段時間內的取樣，每個指標算平均與最大值。"""
    window = [values for moment, values in samples if start <= moment <= end]
    row = {}
    for key, label in MONITOR_METRICS:
        series = [values[key] for values in window if key in values]
        row[f"Avg {label}"] = round(sum(series) / len(series), 2) if series else ""
        row[f"Max {label}"] = round(max(series), 2) if series else ""
    return row


def stat(metrics, key, field="mean", status="successful"):
    """讀 metrics[key][status][field]，缺值一律當 0，避免整份報表因單一欄位炸掉。"""
    node = metrics.get(key, {}).get(status, {})
    if field.startswith("p"):
        return node.get("percentiles", {}).get(field, 0.0) or 0.0
    return node.get(field, 0.0) or 0.0


def describe_strategy(strategy):
    """回傳 (顯示用字串, 併發數)。"""
    kind = strategy.get("type_", "unknown")
    # concurrent 用 streams，throughput/rate 類的用 rate，其餘退回 max_concurrency。
    level = strategy.get("streams")
    if level is None:
        level = strategy.get("rate")
    if level is None:
        level = strategy.get("max_concurrency")
    return kind, level if level is not None else ""


def summarise(path, timestamp="", samples=()):
    """把一份 guidellm JSON 轉成多列 dict，一個併發等級一列。"""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)

    model = data.get("config", {}).get("spec", {}).get("backend", {}).get("model", "")
    # 用「資料夾名/檔名」當 Run 標籤，多輪結果併在一起時才分得出來。
    run = os.path.basename(os.path.dirname(os.path.abspath(path)))
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem != run:
        run = f"{run}/{stem}"

    rows = []
    for benchmark in data.get("benchmarks", []):
        metrics = benchmark.get("metrics", {})
        totals = metrics.get("request_totals", {})
        strategy, concurrency = describe_strategy(benchmark.get("config", {}).get("strategy", {}))

        # duration 已經是「扣掉 warmup 之後」的量測區間（warmup_duration 落在 start_time 之前），
        # 而 token / request 總數同樣只涵蓋量測區間，所以兩者相除才是對得起來的吞吐量。
        duration = benchmark.get("duration", 0.0) or 0.0
        # 監控是整輪連續取樣的，這裡用每個併發等級自己的起訖時間切窗，
        # 各列才會對應到自己那一段的資源用量（warmup 已經落在 start_time 之前）。
        start = benchmark.get("start_time")
        end = benchmark.get("end_time")
        successful = totals.get("successful", 0)
        input_tokens = stat(metrics, "prompt_token_count", "total_sum")
        output_tokens = stat(metrics, "output_token_count", "total_sum")
        total_tokens = stat(metrics, "total_token_count", "total_sum")
        per_sec = (lambda value: value / duration) if duration > 0 else (lambda value: 0.0)

        row = {
            "Timestamp": timestamp,
            "Run": run,
            "Model": model,
            "Strategy": strategy,
            "Concurrency": concurrency,
            "Successful requests": successful,
            "Errored requests": totals.get("errored", 0),
            "Benchmark duration (s)": round(duration, 2),
            "Total input tokens": int(input_tokens),
            "Total generated tokens": int(output_tokens),
            "Request throughput (req/s)": round(per_sec(successful), 2),
            "Output token throughput (tok/s)": round(per_sec(output_tokens), 2),
            "Total token throughput (tok/s)": round(per_sec(total_tokens), 2),
            "Mean TTFT (ms)": round(stat(metrics, "time_to_first_token_ms", "mean"), 2),
            "Median TTFT (ms)": round(stat(metrics, "time_to_first_token_ms", "median"), 2),
            "P90 TTFT (ms)": round(stat(metrics, "time_to_first_token_ms", "p90"), 2),
            "P99 TTFT (ms)": round(stat(metrics, "time_to_first_token_ms", "p99"), 2),
            "Mean TPOT (ms)": round(stat(metrics, "time_per_output_token_ms", "mean"), 2),
            "Median TPOT (ms)": round(stat(metrics, "time_per_output_token_ms", "median"), 2),
            "P90 TPOT (ms)": round(stat(metrics, "time_per_output_token_ms", "p90"), 2),
            "P99 TPOT (ms)": round(stat(metrics, "time_per_output_token_ms", "p99"), 2),
            # ITL 只算 token 之間的間隔（不含第一顆 token），TPOT 則把 TTFT 攤進去，兩者會有落差。
            "Mean ITL (ms)": round(stat(metrics, "inter_token_latency_ms", "mean"), 2),
            "Median ITL (ms)": round(stat(metrics, "inter_token_latency_ms", "median"), 2),
            "P90 ITL (ms)": round(stat(metrics, "inter_token_latency_ms", "p90"), 2),
            "P99 ITL (ms)": round(stat(metrics, "inter_token_latency_ms", "p99"), 2),
            # request_latency 是秒，其餘延遲指標都是毫秒，這裡統一成毫秒。
            "Median E2EL Latency (ms)": round(stat(metrics, "request_latency", "median") * 1000, 2),
        }
        if samples and start is not None and end is not None:
            row.update(monitor_stats(samples, start, end))
        else:
            row.update({column: "" for column in MONITOR_COLUMNS})
        rows.append(row)
    return rows


def check_existing_header(path):
    """append 前確認舊檔的表頭跟現在的欄位一致，避免整份 CSV 欄位錯位。"""
    with open(path, newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle), [])
    if header != COLUMNS:
        sys.exit(
            f"Existing CSV has a different header, refusing to append: {path}\n"
            f"  existing: {header}\n"
            f"  expected: {COLUMNS}\n"
            "把舊檔改名或刪掉後再跑一次。"
        )


def print_text(rows, stream):
    """印出跟 vLLM benchmark 腳本同樣版型的文字摘要，方便直接貼進報告。"""
    for row in rows:
        print("=" * 48, file=stream)
        label = f"{row['Timestamp']}  |  " if row["Timestamp"] else ""
        print(f"{label}{row['Run']}  |  {row['Strategy']} @ {row['Concurrency']}", file=stream)
        print("-" * 48, file=stream)
        for key in TEXT_THROUGHPUT:
            print(f"{key + ':':<33}{row[key]}", file=stream)
        print(f"\n{' Latency Metrics ':-^48}", file=stream)
        for key in TEXT_LATENCY:
            print(f"{key + ':':<33}{row[key]}", file=stream)
        # 沒有取樣資料的那幾輪就不印這一段，版面維持跟以前一樣。
        if any(row.get(key, "") != "" for key in TEXT_RESOURCE):
            print(f"\n{' Resource Usage ':-^48}", file=stream)
            for key in TEXT_RESOURCE:
                print(f"{key + ':':<33}{row[key]}", file=stream)
        print("=" * 48 + "\n", file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="guidellm 結果資料夾或 JSON 檔（可給多個以便比較）")
    parser.add_argument("-o", "--output", help="CSV 輸出路徑，預設寫到 stdout")
    parser.add_argument("--no-text", action="store_true", help="只輸出 CSV，不印文字摘要")
    parser.add_argument("-t", "--timestamp", default="", help="這一輪的時間戳記，寫進 Timestamp 欄位")
    parser.add_argument("--append", action="store_true",
                        help="把結果接在既有 CSV 後面（沿用原檔的表頭），而不是覆寫")
    parser.add_argument("-m", "--monitor",
                        help=f"benchmark-monitor.sh 的取樣 CSV；預設抓結果資料夾裡的 {MONITOR_FILENAME}")
    args = parser.parse_args()

    rows = []
    for path in args.paths:
        for result_file in find_result_files(path):
            # 沒指定 -m 就找同一個資料夾裡的取樣檔；找不到就只是資源欄留空。
            monitor_path = args.monitor or os.path.join(
                os.path.dirname(os.path.abspath(result_file)), MONITOR_FILENAME)
            rows.extend(summarise(result_file, args.timestamp, load_monitor(monitor_path)))

    if not rows:
        sys.exit("No benchmarks found in the given results.")

    # CSV 走 stdout 時，文字摘要改印到 stderr，避免污染可被導向的輸出。
    if not args.no_text:
        print_text(rows, sys.stderr if not args.output else sys.stdout)

    # 只有「檔案已存在且有內容」時才真的 append；否則照常寫一份含表頭的新檔。
    append = bool(args.output) and args.append and os.path.isfile(args.output) and os.path.getsize(args.output) > 0
    if append:
        check_existing_header(args.output)

    if args.output:
        handle = open(args.output, "a" if append else "w", newline="", encoding="utf-8")
    else:
        handle = sys.stdout
    try:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if not append:
            writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            handle.close()
            verb = "Appended" if append else "Wrote"
            print(f"{verb} {len(rows)} rows to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
