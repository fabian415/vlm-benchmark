#!/usr/bin/env python3
"""把 ShareGPT4V-100K 攤平成 guidellm 吃得下的格式，並備妥圖檔。

原始 JSON 的 conversations 是 [{from, value}, ...]，guidellm 的 text_column
只接受字串（最後會進 add_text_metrics 被 tokenize），所以這裡取第一輪 human
的提問攤平成 question 欄位，image 改寫成絕對路徑。

只取 COCO 子集：它是 100K 裡最大的一塊（50,027 筆），且每張圖都能從
images.cocodataset.org 單獨抓，不必下載其他來源的數十 GB 壓縮包。

用法：
    ./prepare-sharegpt4v.py -n 1200
    ./prepare-sharegpt4v.py -n 1200 --jobs 32 --out sharegpt4v_1k.json
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COCO_PREFIX = "coco/train2017/"
COCO_URL = "http://images.cocodataset.org/train2017/"


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path,
                        default=here / "sharegpt4v_instruct_gpt4-vision_cap100k.json",
                        help="原始 ShareGPT4V JSON")
    parser.add_argument("--out", type=Path, default=here / "sharegpt4v_coco.json",
                        help="輸出的攤平 JSON，給 yaml 的 path 用")
    parser.add_argument("--images-dir", type=Path, default=here / "images" / "coco" / "train2017",
                        help="圖檔落地目錄")
    parser.add_argument("-n", "--count", type=int, default=1200,
                        help="要幾筆。務必 >= yaml 的 data_loader.samples")
    parser.add_argument("-j", "--jobs", type=int, default=16, help="下載並行度")
    parser.add_argument("--skip-download", action="store_true",
                        help="只重產 JSON，不下載圖（圖已備妥時用）")
    return parser.parse_args()


def first_human_prompt(record: dict) -> str | None:
    """取第一輪 human 的提問，並拿掉 <image> 佔位符。

    圖片是由 encode_media 另外掛成 multimodal content 送出的，
    提示詞裡再留一個 <image> 字面值只會變成多餘的 token。
    """
    for turn in record.get("conversations", []):
        if turn.get("from") != "human":
            continue
        text = turn.get("value", "").replace("<image>", "").strip()
        return text or "Describe this image in detail."
    return None


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  下載失敗 {url}: {exc}", file=sys.stderr)
        return False
    if not data:
        return False
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True


def main() -> int:
    args = parse_args()
    if not args.src.is_file():
        print(f"找不到來源檔：{args.src}", file=sys.stderr)
        return 1

    print(f"讀取 {args.src}（約 130MB，需要一點時間）...")
    with args.src.open(encoding="utf-8") as handle:
        records = json.load(handle)

    # 不 shuffle：guidellm 預設也是 shuffle: false，前後兩次跑的是同一批圖才可比較。
    candidates = []
    for record in records:
        image = record.get("image", "")
        if not image.startswith(COCO_PREFIX):
            continue
        prompt = first_human_prompt(record)
        if prompt is None:
            continue
        candidates.append((Path(image).name, prompt))
        if len(candidates) >= args.count:
            break

    if len(candidates) < args.count:
        print(f"警告：只湊到 {len(candidates)} 筆，少於要求的 {args.count}", file=sys.stderr)

    args.images_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_download:
        ready = {name for name, _ in candidates
                 if (args.images_dir / name).is_file()}
    else:
        print(f"下載 {len(candidates)} 張圖到 {args.images_dir} ...")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = pool.map(
                lambda item: (item[0], download(COCO_URL + item[0], args.images_dir / item[0])),
                candidates,
            )
            ready = {name for name, ok in results if ok}

    # 任何一筆讀不到圖，guidellm 會在請求當下炸掉，所以缺圖的直接剔除。
    rows = [
        {"question": prompt, "image": str((args.images_dir / name).resolve())}
        for name, prompt in candidates
        if name in ready
    ]

    with args.out.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=1)

    print(f"完成：{len(rows)} 筆寫進 {args.out}")
    if not rows:
        return 1
    print(f"  範例 question: {rows[0]['question'][:70]}...")
    print(f"  範例 image:    {rows[0]['image']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
