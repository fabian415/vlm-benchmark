#!/usr/bin/env python3
"""把 ShareGPT_V3 攤平成 guidellm 吃得下的格式（純文字 LLM 壓測用）。

原始 JSON 的 conversations 是 [{from, value}, ...]，guidellm 的 text_column
只接受字串（最後會進 add_text_metrics 被 tokenize），所以這裡取第一輪 human
的提問攤平成 question 欄位。

直接餵原始檔會看到滿螢幕的
    Skipping data row due to error: 'list' object has no attribute 'split'
那是 94,145 筆裡有 550 筆的 conversations 是空陣列 []，攤不平也轉不成字串。
被跳掉的列會讓 data_loader.samples 的 prompt 池往後多吃幾筆，
前後兩次跑到的樣本邊界就對不齊了，所以在這裡先濾乾淨。

來源檔有 672MB，json.load 整包吃進來要好幾 GB 記憶體，
這裡改成逐筆串流解析，記憶體只吃一個 1MB 的緩衝區。

用法：
    ./prepare-sharegpt.py -n 1200
    ./prepare-sharegpt.py -n 1200 --out sharegpt_1k.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CHUNK = 1 << 20


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path,
                        default=here / "ShareGPT_V3_unfiltered_cleaned_split.json",
                        help="原始 ShareGPT_V3 JSON")
    parser.add_argument("--out", type=Path, default=here / "sharegpt_llm.json",
                        help="輸出的攤平 JSON，給 yaml 的 path 用")
    parser.add_argument("-n", "--count", type=int, default=1200,
                        help="要幾筆。務必 >= yaml 的 data_loader.samples")
    parser.add_argument("--min-chars", type=int, default=1,
                        help="提問至少要幾個字元，太短的提問 prefill 量沒有代表性")
    # ShareGPT 的提問長度極度偏斜：前 1200 筆的 median 只有 119 字元，
    # p99 是 11432，最長那筆卻有 90317 字元（≈22K tokens）。
    # 這種單筆就吃掉整輪一半 prefill 的離群值會汙染 mean TTFT 與吞吐量，
    # 跟 vlm yaml 那邊限制 max_size: 512 是同一個理由。
    # 預設 16000（≈4K tokens）只砍掉約 0.4% 的尾巴，不動整體分佈。設 0 表示不限。
    parser.add_argument("--max-chars", type=int, default=16000,
                        help="提問最多幾個字元，砍掉離群的超長 prompt；0 表示不限")
    return parser.parse_args()


def iter_records(path: Path):
    """逐筆吐出最外層陣列的元素，不把整份檔案讀進記憶體。"""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as handle:
        buf = handle.read(CHUNK)
        start = buf.find("[")
        if start < 0:
            raise ValueError(f"{path} 不是以 JSON 陣列開頭")
        buf = buf[start + 1:]

        while True:
            # 吃掉元素之間的空白與逗號，緩衝區見底就補一塊。
            while True:
                buf = buf.lstrip(" \t\r\n,")
                if buf:
                    break
                chunk = handle.read(CHUNK)
                if not chunk:
                    return
                buf = chunk
            if buf[0] == "]":
                return

            # 一筆記錄可能跨越好幾個 chunk，解不出來就繼續補。
            while True:
                try:
                    record, end = decoder.raw_decode(buf)
                except ValueError:
                    chunk = handle.read(CHUNK)
                    if not chunk:
                        raise
                    buf += chunk
                    continue
                break

            yield record
            buf = buf[end:]


def first_human_prompt(record: dict) -> str | None:
    """取第一輪 human 的提問。conversations 為空（那 550 筆）時回 None。"""
    for turn in record.get("conversations") or []:
        if turn.get("from") != "human":
            continue
        text = (turn.get("value") or "").strip()
        return text or None
    return None


def main() -> int:
    args = parse_args()
    if not args.src.is_file():
        print(f"找不到來源檔：{args.src}", file=sys.stderr)
        return 1

    print(f"串流讀取 {args.src} ...")
    rows: list[dict[str, str]] = []
    scanned = 0
    skipped_empty = 0
    skipped_short = 0
    skipped_long = 0

    # 不 shuffle：guidellm 預設也是 shuffle: false，前後兩次跑的是同一批 prompt 才可比較。
    for record in iter_records(args.src):
        scanned += 1
        prompt = first_human_prompt(record)
        if prompt is None:
            skipped_empty += 1
            continue
        if len(prompt) < args.min_chars:
            skipped_short += 1
            continue
        if args.max_chars and len(prompt) > args.max_chars:
            skipped_long += 1
            continue
        rows.append({"question": prompt})
        if len(rows) >= args.count:
            break

    if len(rows) < args.count:
        print(f"警告：只湊到 {len(rows)} 筆，少於要求的 {args.count}", file=sys.stderr)

    with args.out.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=1)

    print(f"完成：掃過 {scanned} 筆，{len(rows)} 筆寫進 {args.out}")
    print(f"  跳過 無 human 提問／conversations 為空：{skipped_empty}")
    print(f"  跳過 提問短於 {args.min_chars} 字元：{skipped_short}")
    print(f"  跳過 提問長於 {args.max_chars} 字元：{skipped_long}")
    if not rows:
        return 1
    lengths = sorted(len(row["question"]) for row in rows)
    print(f"  提問長度（字元）min/median/p99/max："
          f"{lengths[0]} / {lengths[len(lengths) // 2]}"
          f" / {lengths[int(len(lengths) * 0.99)]} / {lengths[-1]}")
    print(f"  範例 question: {rows[0]['question'][:70]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
