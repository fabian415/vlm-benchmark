#!/usr/bin/env python3
"""Summarise guidellm result folders into one comparable CSV.

guidellm 自己輸出的 vlm.csv 有兩層表頭、上百個欄位，不適合直接拿來比較。
這支腳本改讀同一輪的 vlm.json（結構化、欄位穩定），每個併發等級輸出一列。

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

# 文字區塊裡要印出來的欄位（識別欄不印，改放在標題列）。
TEXT_THROUGHPUT = COLUMNS[5:13]
TEXT_LATENCY = COLUMNS[13:]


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


def summarise(path, timestamp=""):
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
        successful = totals.get("successful", 0)
        input_tokens = stat(metrics, "prompt_token_count", "total_sum")
        output_tokens = stat(metrics, "output_token_count", "total_sum")
        total_tokens = stat(metrics, "total_token_count", "total_sum")
        per_sec = (lambda value: value / duration) if duration > 0 else (lambda value: 0.0)

        rows.append({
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
        })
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
        print("=" * 48 + "\n", file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="guidellm 結果資料夾或 JSON 檔（可給多個以便比較）")
    parser.add_argument("-o", "--output", help="CSV 輸出路徑，預設寫到 stdout")
    parser.add_argument("--no-text", action="store_true", help="只輸出 CSV，不印文字摘要")
    parser.add_argument("-t", "--timestamp", default="", help="這一輪的時間戳記，寫進 Timestamp 欄位")
    parser.add_argument("--append", action="store_true",
                        help="把結果接在既有 CSV 後面（沿用原檔的表頭），而不是覆寫")
    args = parser.parse_args()

    rows = []
    for path in args.paths:
        for result_file in find_result_files(path):
            rows.extend(summarise(result_file, args.timestamp))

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
