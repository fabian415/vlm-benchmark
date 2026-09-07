#!/usr/bin/env python3
"""把 ShareGPT4Video 攤平成 guidellm 吃得下的格式，並把影片裁成同規格短片。

跟 prepare-sharegpt4v.py 同一個思路，只是模態換成影片，多做一件事：統一裁片。

為什麼一定要裁：guidellm 的 encode_video 只有 encode_type 一個參數，沒有
image_kwargs 那種 max_size / 抽幀 / 降 fps，整支檔案會原封不動 base64 塞進
request body。而 vLLM 收到之後會先解碼成影格，視覺編碼器吃的是「影格數 x
解析度」—— 這才是 prefill 成本的來源。ShareGPT4Video 的原始片長從幾秒到幾
分鐘都有，不裁齊的話各併發等級抽到的工作量天差地遠，量出來的 TTFT / 吞吐量
根本不能互相比較。所以這裡用 ffmpeg 把每支統一成同樣的秒數 / 解析度 / fps，
最後再用 ffprobe 驗一次每支的幀數與解析度真的一致。

至於檔案大小各支不同，那是 libx264 的 CRF 在反映畫面複雜度（空曠的路 vs
繁忙的路口），只影響 HTTP body 的傳輸量，不影響 prefill，不必在意。真的想
連 byte 數都齊再用 --video-bitrate。

用法（先照 benchmark-run-vlm.yaml 方案 C 的說明把 zip 解好）：
    ./prepare-sharegpt4video.py -n 1200 \
        --src ShareGPT4Video/sharegpt4video_mix181k_vqa-153k_share-cap-28k.json \
        --videos-dir ShareGPT4Video/videos

沒有 ffmpeg、或想直接用原始檔時加 --no-clip，並用 --max-mb 擋掉離群的大檔。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm", ".mov", ".avi")
VIDEO_KEYS = ("video", "video_path", "videos")
DEFAULT_PROMPT = "Describe what happens in this video in detail."
# 排最後一段時，跟來源結尾至少要留這麼多秒的餘裕，免得少切到影格。
DURATION_MARGIN = 0.5


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", type=Path, default=None,
                        help="ShareGPT4Video 的指令資料 json / jsonl。"
                             "不給的話就直接掃 --videos-dir，配上固定的預設提問。")
    parser.add_argument("--videos-dir", type=Path, default=here / "videos",
                        help="zip 解開後的影片根目錄")
    parser.add_argument("--out", type=Path, default=here / "sharegpt4video_clips.json",
                        help="輸出的攤平 json，給 yaml 的 path 用")
    parser.add_argument("--clips-dir", type=Path,
                        default=here / "videos" / "sharegpt4video_clips",
                        help="裁好的短片落地目錄")
    parser.add_argument("-n", "--count", type=int, default=1200,
                        help="要幾筆。務必 >= yaml 的 constraints.max_requests")
    parser.add_argument("--segments-per-video", type=int, default=1,
                        help="每支來源影片最多切幾段。來源數量不夠時用這個擴充"
                             "樣本數，例如 40 秒的 bdd100k 切 4 秒最多 10 段。"
                             "實際段數依各片長度而定")
    parser.add_argument("--segment-stride", type=float, default=None,
                        help="兩段之間的起點間隔，預設等於 --clip-seconds"
                             "（互不重疊）。設得比片長小就會重疊，可以再多榨出"
                             "幾倍樣本 —— 每段的影格數與解析度不變，byte 內容"
                             "也各不相同，對效能壓測沒有影響")
    parser.add_argument("-j", "--jobs", type=int, default=8, help="ffmpeg 並行度")
    parser.add_argument("--clip-seconds", type=float, default=4.0,
                        help="每支裁成幾秒")
    parser.add_argument("--clip-width", type=int, default=640,
                        help="裁片寬度。輸出是固定畫布，來源比例不同就補黑邊，"
                             "確保每支的像素量（也就是 token 數）完全一樣")
    parser.add_argument("--clip-height", type=int, default=360,
                        help="裁片高度")
    parser.add_argument("--clip-fps", type=float, default=8.0,
                        help="裁片 fps。影片 token 數跟取樣幀數直接相關")
    parser.add_argument("--video-bitrate", default=None,
                        help="改用近似定位元率編碼，例如 500k。預設走 libx264 的 "
                             "CRF（定品質），畫面複雜的片子檔案自然比較大 —— "
                             "那只影響 HTTP body 大小，不影響 prefill 成本，"
                             "所以通常不需要設")
    parser.add_argument("--no-clip", action="store_true",
                        help="不裁片，直接引用原始檔（各筆 payload 大小會不一致）")
    parser.add_argument("--max-mb", type=float, default=8.0,
                        help="--no-clip 時，超過這個大小的原始檔直接剔除")
    return parser.parse_args()


def index_videos(videos_dir: Path) -> dict[str, Path]:
    """用檔名建索引。zip 解開後的目錄層級各來源不一，靠 basename 對最穩。"""
    index: dict[str, Path] = {}
    for path in videos_dir.rglob("*"):
        if path.suffix.lower() in VIDEO_SUFFIXES and path.is_file():
            index.setdefault(path.name, path)
    return index


def load_records(src: Path) -> list[dict]:
    text = src.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def record_video_name(record: dict) -> str | None:
    for key in VIDEO_KEYS:
        value = record.get(key)
        if isinstance(value, list):
            value = value[0] if value else None
        if isinstance(value, str) and value:
            return Path(value).name
    return None


def first_human_prompt(record: dict) -> str:
    """取第一輪 human 的提問，並拿掉 <video> / <image> 佔位符。

    影片是由 encode_media 另外掛成 multimodal content 送出的，
    提示詞裡再留一個字面值只會變成多餘的 token。
    """
    for turn in record.get("conversations", []):
        if turn.get("from") != "human":
            continue
        text = turn.get("value", "")
        for token in ("<video>", "<image>"):
            text = text.replace(token, "")
        return text.strip() or DEFAULT_PROMPT
    return DEFAULT_PROMPT


def expected_frames(args: argparse.Namespace) -> int:
    """一段短片應該有的影格數。這是 prefill 成本的直接來源。"""
    return max(1, round(args.clip_seconds * args.clip_fps))


def clip(src: Path, dest: Path, args: argparse.Namespace,
         start: float = 0.0) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    command = [
        "ffmpeg", "-y", "-v", "error",
        # -ss 放在 -i 前面走 input seeking，不必解碼整段才跳到目標位置。
        # 後面反正要重新編碼，關鍵影格對不齊也不影響。
        "-ss", str(start),
        "-i", str(src),
        "-t", str(args.clip_seconds),
        # 固定畫布：先等比縮到塞得進 WxH，再補黑邊填滿。
        # ⚠️ 不能只指定高度讓寬度自己跑（scale=-2:360）—— 直式或非 16:9 的來源
        #    會縮出 202x360 這種寬度，像素量跟 640x360 差三倍，token 數也跟著差，
        #    工作量就對不齊了。黑邊一樣要吃 token，但每支吃的量完全相同。
        "-vf", ("scale=%d:%d:force_original_aspect_ratio=decrease,"
                "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,fps=%s,setsar=1"
                % (args.clip_width, args.clip_height,
                   args.clip_width, args.clip_height, args.clip_fps)),
        # 再上一道保險：明確限制輸出幀數，避免來源長度的零頭讓某幾支多一幀。
        "-frames:v", str(expected_frames(args)),
        "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ]
    if args.video_bitrate:
        # 加上 maxrate/bufsize 才會真的收斂到目標位元率，只給 -b:v 的話
        # libx264 仍會依畫面複雜度大幅浮動。
        command += [
            "-b:v", args.video_bitrate,
            "-maxrate", args.video_bitrate,
            "-bufsize", args.video_bitrate,
        ]
    command.append(str(dest))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        print("  裁片失敗 %s: %s" % (src.name, result.stderr.strip()[:160]),
              file=sys.stderr)
        dest.unlink(missing_ok=True)
        return False
    return True


def probe_duration(path: Path) -> float | None:
    """回傳來源影片的秒數，讀不到就回 None。"""
    command = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def plan_segments(
    candidates: list[tuple[Path, str]],
    args: argparse.Namespace,
) -> list[tuple[Path, Path, str, float]]:
    """把來源影片展開成 (來源, 輸出, 提問, 起始秒數) 的裁片工作。

    來源支數不夠時，靠「一支切多段」把樣本數撐起來。段的起點間隔是
    --segment-stride，預設等於 --clip-seconds（互不重疊）。

    間隔小於片長就會重疊。這對效能壓測完全沒問題：每段的影格數與解析度仍然
    一模一樣（prefill 成本相同），而 byte 內容各不相同（media hash 不同，
    vLLM 的 mm-processor cache 不會誤中）。相鄰段畫面相似只影響「內容多樣性」，
    而我們量的是延遲與吞吐量，不是準確度。

    以 segment index 為外層繞著跑：先把每支的第 0 段排完、再排第 1 段。
    這樣即使最後被 --count 截斷，拿到的也是涵蓋最多來源的一批。
    """
    if args.segments_per_video <= 1:
        return [
            (path, args.clips_dir / (path.stem + ".mp4"), prompt, 0.0)
            for path, prompt in candidates
        ]

    stride = args.segment_stride or args.clip_seconds

    print("  探測 %d 支來源的長度..." % len(candidates))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        durations = list(pool.map(lambda item: probe_duration(item[0]), candidates))

    # 每支能切幾段由自己的長度決定，短片自然少切幾段。
    # 最後一段的結尾不能超出來源長度，所以扣掉一個片長再除以間隔。
    per_video: list[int] = []
    for duration in durations:
        if duration is None:
            # 長度讀不到就保守地只切第一段，事後由 report_uniformity 把關。
            per_video.append(1)
            continue
        # 留一點安全邊界：ffprobe 讀的是容器宣告的長度，跟實際能解出來的影格
        # 常有零點幾秒的零頭。壓線切最後一段就會少個一兩幀。
        usable = duration - args.clip_seconds - DURATION_MARGIN
        if usable < 0:
            # 比片長還短的來源直接跳過：硬切出來的短片影格數會不足，
            # 混進去就毀掉「每筆工作量一致」這個前提。
            per_video.append(0)
            continue
        per_video.append(min(args.segments_per_video, 1 + int(usable // stride)))

    skipped = sum(1 for count in per_video if count == 0)
    if skipped:
        print("  跳過 %d 支短於 %.1fs 的來源" % (skipped, args.clip_seconds))

    # 混用多份資料集時，不同目錄下可能有同 stem 的來源（例如 x.mp4 與 x.mov）。
    # 輸出檔名只用 stem 的話會互相覆蓋，json 裡就出現重複的影片路徑，
    # 那批請求會直接吃到 prefix cache。只有真的撞名時才補上路徑雜湊。
    stem_owners: dict[str, set[str]] = {}
    for path, _ in candidates:
        stem_owners.setdefault(path.stem, set()).add(str(path))
    clashing = {stem for stem, owners in stem_owners.items() if len(owners) > 1}
    if clashing:
        print("  %d 組來源檔名撞號，輸出會補上路徑雜湊區隔" % len(clashing))

    def dest_stem(path: Path) -> str:
        if path.stem not in clashing:
            return path.stem
        digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:6]
        return "%s_%s" % (path.stem, digest)

    tasks: list[tuple[Path, Path, str, float]] = []
    for index in range(args.segments_per_video):
        for (path, prompt), count in zip(candidates, per_video):
            if index >= count:
                continue
            dest = args.clips_dir / ("%s_seg%03d.mp4" % (dest_stem(path), index))
            tasks.append((path, dest, prompt, index * stride))
    overlap = "" if stride >= args.clip_seconds else "，重疊 %.1fs" % (
        args.clip_seconds - stride
    )
    print("  可切出 %d 段（平均每支 %.1f 段，間隔 %.1fs%s）"
          % (len(tasks), len(tasks) / max(len(candidates), 1), stride, overlap))
    return tasks


def probe(path: Path) -> tuple[int, int, int] | None:
    """回傳 (width, height, frames)，讀不到就回 None。"""
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=width,height,nb_read_packets",
        "-of", "csv=p=0", str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    parts = result.stdout.strip().split(",")
    if len(parts) < 3:
        return None
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None


def enforce_uniformity(rows: list[dict], jobs: int) -> list[dict]:
    """只留下「影格數 x 解析度」跟多數派一致的短片，其餘剔除。

    這才是決定 prefill 成本的量：vLLM 收到 base64 會先解碼成影格，視覺編碼器
    吃的是幀數與解析度，跟檔案有幾個 byte 無關。檔案大小的差異只是 libx264 的
    CRF 在反映畫面複雜度（空曠的路 vs 繁忙的路口），影響的僅是 HTTP body 的
    傳輸量，不該拿來當工作量對不對齊的判準。

    以「實際量到的多數派」為準而不是用參數推算，這樣不管 ffmpeg 在邊界情況做了
    什麼，輸出的 json 都保證是同一個規格。
    """
    if shutil.which("ffprobe") is None:
        print("  （找不到 ffprobe，略過影格數 / 解析度的一致性檢查）")
        return rows

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        shapes = list(pool.map(lambda row: probe(Path(row["video"])), rows))

    counts = Counter(shape for shape in shapes if shape is not None)
    if not counts:
        print("  ⚠️ ffprobe 一支都讀不到，無法確認一致性。", file=sys.stderr)
        return rows

    target, kept_count = counts.most_common(1)[0]
    width, height, frames = target
    if kept_count == len(rows):
        print("  一致性 OK：每支都是 %dx%d、%d 幀，各併發等級的 prefill 量對齊。"
              % (width, height, frames))
        return rows

    print("  規格以多數派為準：%dx%d、%d 幀（%d 支）。剔除不合的 %d 支："
          % (width, height, frames, kept_count, len(rows) - kept_count))
    for shape, count in counts.most_common()[1:6]:
        print("       %dx%d %d 幀 -> %d 支" % (shape[0], shape[1], shape[2], count))
    unreadable = sum(1 for shape in shapes if shape is None)
    if unreadable:
        print("       ffprobe 讀不到 -> %d 支" % unreadable)
    return [row for row, shape in zip(rows, shapes) if shape == target]


def main() -> int:
    args = parse_args()

    if not args.videos_dir.is_dir():
        print("找不到影片目錄：%s" % args.videos_dir, file=sys.stderr)
        return 1

    print("掃描 %s ..." % args.videos_dir)
    index = index_videos(args.videos_dir)
    if not index:
        print("影片目錄裡沒有任何影片檔（%s）" % ", ".join(VIDEO_SUFFIXES),
              file=sys.stderr)
        return 1
    print("  找到 %d 支影片" % len(index))

    # 一支來源最多切 segments_per_video 段，所以取這麼多支就夠湊滿 --count。
    # 多取一些當緩衝，因為短片切不滿設定的段數。
    segments = max(1, args.segments_per_video)
    source_cap = args.count if segments == 1 else -(-args.count // segments) * 2

    # 不 shuffle：guidellm 預設也是 shuffle: false，前後兩次跑的是同一批片才可比較。
    candidates: list[tuple[Path, str]] = []
    seen: set[str] = set()

    if args.src is not None:
        if not args.src.is_file():
            print("找不到來源檔：%s" % args.src, file=sys.stderr)
            return 1
        print("讀取 %s（檔案很大，需要一點時間）..." % args.src)
        for record in load_records(args.src):
            name = record_video_name(record)
            if name is None or name in seen:
                continue
            path = index.get(name)
            if path is None:
                continue
            seen.add(name)
            candidates.append((path, first_human_prompt(record)))
            if len(candidates) >= source_cap:
                break
    else:
        for name in sorted(index):
            candidates.append((index[name], DEFAULT_PROMPT))
            if len(candidates) >= source_cap:
                break

    if len(candidates) < source_cap:
        print("提醒：只有 %d 支來源可用（要湊滿 %d 筆需要 %d 支）"
              % (len(candidates), args.count, source_cap), file=sys.stderr)
    if not candidates:
        print("沒有任何一筆的影片檔對得上，請確認 --videos-dir 是解壓後的根目錄。",
              file=sys.stderr)
        return 1

    # 任何一筆讀不到影片，guidellm 會在請求當下炸掉，所以失敗的直接剔除。
    if args.no_clip:
        limit = int(args.max_mb * 1024 * 1024)
        rows = [
            {"question": prompt, "video": str(path.resolve())}
            for path, prompt in candidates
            if path.stat().st_size <= limit
        ]
        dropped = len(candidates) - len(rows)
        if dropped:
            print("剔除 %d 筆超過 %.1f MB 的原始檔" % (dropped, args.max_mb))
    else:
        if shutil.which("ffmpeg") is None:
            print("找不到 ffmpeg。請安裝（apt install ffmpeg）或改用 --no-clip。",
                  file=sys.stderr)
            return 1
        if args.segments_per_video > 1 and shutil.which("ffprobe") is None:
            print("--segments-per-video 需要 ffprobe 來讀來源長度（apt install ffmpeg）。",
                  file=sys.stderr)
            return 1
        args.clips_dir.mkdir(parents=True, exist_ok=True)
        # 多排 5% 當備料：等一下 enforce_uniformity 會剔掉規格不合的，
        # 有備料才填得回 --count。
        targets = plan_segments(candidates, args)[:int(args.count * 1.05) + 8]
        if len(targets) < args.count:
            print("警告：只切得出 %d 筆，少於要求的 %d。"
                  "加大 --segments-per-video、縮短 --segment-stride，"
                  "或再下載一包來源影片。" % (len(targets), args.count),
                  file=sys.stderr)
        print("裁 %d 段到 %s（%.1fs / %dx%d / %s fps / %d 幀）..."
              % (len(targets), args.clips_dir, args.clip_seconds,
                 args.clip_width, args.clip_height, args.clip_fps,
                 expected_frames(args)))
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            oks = list(pool.map(
                lambda item: clip(item[0], item[1], args, item[3]), targets))
        rows = [
            {"question": prompt, "video": str(dest.resolve())}
            for (_, dest, prompt, _offset), ok in zip(targets, oks)
            if ok
        ]

    if not rows:
        print("一筆都沒產出。", file=sys.stderr)
        return 1

    if not args.no_clip:
        rows = enforce_uniformity(rows, args.jobs)[:args.count]
        if not rows:
            print("一致性過濾後一筆都不剩。", file=sys.stderr)
            return 1
        if len(rows) < args.count:
            print("  ⚠️ 過濾後只剩 %d 筆，少於要求的 %d。"
                  % (len(rows), args.count), file=sys.stderr)

    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    sizes = [Path(row["video"]).stat().st_size for row in rows]
    mean_mb = sum(sizes) / len(sizes) / 1024 / 1024
    max_mb = max(sizes) / 1024 / 1024
    print("完成：%d 筆寫進 %s" % (len(rows), args.out))
    print("  範例 question: %s..." % rows[0]["question"][:70])
    print("  範例 video:    %s" % rows[0]["video"])
    # 純資訊：base64 會再膨脹 4/3，這是實際塞進 HTTP body 的量。
    # 各支之間有差距是正常的（CRF 定品質），不代表工作量沒對齊。
    print("  檔案大小 mean %.2f MB / max %.2f MB"
          "（base64 後約 %.2f / %.2f MB 進 request body）"
          % (mean_mb, max_mb, mean_mb * 4 / 3, max_mb * 4 / 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
