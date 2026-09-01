# 操作說明

## GuideLLM
GuideLLM 是一個用於評估語言模型在真實工作負載和配置下效能的平台。它模擬與 OpenAI 相容伺服器和 vLLM 原生伺服器的端到端交互，產生反映生產環境使用情況的工作負載模式，並產生詳細的測試報告。
https://vllm-project.github.io/guidellm/main/
## 測試資料集
使用 vLLM 測試相同的資料集
https://docs.vllm.ai/en/latest/benchmarking/cli/
* ShareGPT
* ShareGPT4V(Image)

![螢幕擷取畫面_2026-08-31_135133_1788155546101.png](/xdept/public/autoinsert/螢幕擷取畫面_2026-08-31_135133_1788155546101.png)
### ShareGPT
anon8231489123/ShareGPT_Vicuna_unfiltered 底下的檔案，是 ShareGPT 網站上使用者自願公開分享的真實 ChatGPT 對話紀錄，抓下來去識別化而成。當年是為了訓練 Vicuna 用的，經過 FastChat 的清洗流程：拿掉 HTML、去除「AI 說教／拒答」的樣本，再把過長的對話依 2048 token 切成多個 chunk（檔名裡的 split 就是指這個）。後來因為它是最容易取得的「真實使用者 prompt」語料，變成 **vLLM、TensorRT-LLM、aiperf 這類壓測工具的事實標準資料集**。

#### 資料來源分佈
文字檔案大小: 641.7 MiB
總筆數: 94,145

| 問題 | 筆數 | 百分比 |
| -------- | -------- | -------- |
| conversations 為空 []      |     550 筆 | 0.58% |
|奇數 turn 數（human/gpt 沒配對）|  34,733 筆 | 36.89% |
| 第一輪不是 human              |  34,768 筆 | |
| 完全沒有任何 human turn        |    758 筆  | |

> 這份資料比 ShareGPT4V 髒得多
{.is-danger}

#### input token 長度統計
|資料 |	min	| p25 |	median |	mean |p75 |	p90 |	p99 |	max |
| -------- | -------- | -------- |-------- | -------- | -------- | -------- |-------- |-------- |
|字元數 | 0 |	51 |	108	| 739.2	| 351 |	1,729	| 10,279	| 394,465 |
|token | 0 |	11 |	24 |	176.0 |	82 |	449 |	2,693 |	6,970 |

> mean 是 median 的 7 倍以上，提問長度極度長尾
{.is-danger}

### ShareGPT4V(Image)
ShareGPT4V 的 caption 子集，出自論文 "ShareGPT4V: Improving Large Multi-Modal Models with Better Captions"（arXiv:2311.12793），由 Lin-Chen 團隊發佈。內容是拿現成圖片去問 GPT-4 Vision，把它產生的詳細描述當成訓練資料——所以 gpt 那一端是模型生成的 caption，不是人類寫的。授權是 CC BY-NC 4.0，另外還要遵守 OpenAI 的使用條款。

#### 資料來源分佈
|來源|圖片數量|分布|
| -------- | -------- | -------- |
| **coco/train2017**  |   **50,027** |  **49.03%** |
|llava/llava_pretrain  |  30,000 |  29.40% |
|sam/images    |          20,000 |  19.60% |
|wikiart/images   |          500 |   0.49% |
|share_textvqa/images  |     500 |   0.49% |
|web-landmark/images   |     500 |   0.49% |
|web-celebrity/images  |     498 |   0.49% |

文字檔案大小: 127.7 MB
總筆數: 102,025
圖檔格式:	.jpg

#### input 與 output token 長度統計
|資料 |	min	| p25 |	median |	mean |p75 |	p90 |	p99 |	max |
| -------- | -------- | -------- |-------- | -------- | -------- | -------- |-------- |-------- |
|input token | 5	| 7 |	9 |	9.3 |	11 | 12 |	12 |	12 |
|output token | 68 | 157 |	190	 |194.4 |	220	 |250	 |316	 | 2,048 |

## 下載 benchmark 腳本

## 伺服器端 (GPU machine)
### 虛擬環境設置 (設置一次)
```cmd=
cd /home/ubuntu/Workspace/fabian/vllm_benchmark
chmod +x vllm-install.sh
./vllm-install.sh
```
### 運行 LLM 或 VLM
運行 LLM 模型，譬如:Qwen/Qwen3-0.6B
```cmd=
cd /home/ubuntu/Workspace/fabian/vllm_benchmark
chmod +x vllm-run.sh
./vllm-run.sh Qwen/Qwen3-0.6B
```
or 

運行 VLM 模型，譬如:Qwen/Qwen3-0.6B
```cmd=
cd /home/ubuntu/Workspace/fabian/vllm_benchmark
chmod +x vllm-run.sh
./vllm-run.sh Qwen/Qwen3-VL-2B-Instruct
```

vllm 運行的細部設置，可以從 vllm-run.yaml 去做調整
vllm-run.yaml
```yml=
# 伺服器的 port number。
port: 8000

# 資料並行組的數量。
# MoE 層將根據張量、預先填充上下文和資料並行大小的乘積進行分片。
data-parallel-size: 1

# 張量平行的數量。
# 按「內部矩陣」切分模型」，降低單一請求的延遲，適合單機多卡。
tensor-parallel-size: 1

# 用於模型執行時的 GPU 記憶體比例，取值範圍為 0 到 1。
# 例如，值為 0.5 表示 GPU 記憶體利用率為 50%。如果未指定，則使用預設值 0.92。
# 此限制為單一實例的限制，僅適用於目前 vLLM 實例。即使在同一 GPU 上運行著另
# 一個 vLLM 實例，也無關緊要。例如，如果在同一 GPU 上執行兩個 vLLM 實例，
# 則可以將每個實例的 GPU 記憶體使用率設定為 0.5。
gpu-memory-utilization: 0.5

# 單一請求可用的最大 context 長度（prompt + 生成，單位為 token）。
# 不設定的話會沿用模型 config 的上限，Qwen3-VL 系列是 262144 (256K)，
# 光是「保證能服務一筆滿長度請求」就需要 28 GiB KV cache，啟動時會直接
# 報 "To serve at least one request with the model's max seq len ..." 而失敗。
# 本 benchmark 的圖片已在 client 端縮到最長邊 512px（約數百個 image token），
# 加上文字 prompt 與輸出也遠低於 32K，因此設 32768 綽綽有餘，
# 對應的 KV cache 需求約 3.5 GiB。
# 若之後要拉高併發（streams 到數百），可再往下調到 8192 換取更多併發空間。
max-model-len: 32768

# 用於量化權重的方法。
# 如果為 `None`，首先檢查模型設定檔中的 `quantization_config` 屬性。如果該屬性
# 也為 `None`，則假定模型權重未量化，並使用 `dtype` 屬性確定權重的資料類型。
quantization: None

# 管道 (pipeline) 的併行數量。
# 按「前後層數」切分模型，適合跨機器或擴展極大規模推論。
pipeline-parallel-size: 1

# 要執行多少個 API 伺服器程序。
# 如果未指定，預設使用 `data-parallel-size` 的值。
#api-server-count: 1
```

## 客戶端
### 虛擬環境設置
```cmd=
cd /home/ubuntu/Workspace/fabian/vllm_benchmark
chmod +x benchmark-install.sh
./benchmark-install.sh
```
### 資料前處理
#### 前處理 ShareGPT 的資料
> 過濾掉一些髒的資料，例如 跳過 提問短於 10 字元或者大於 10000 字元的資料
{.is-info}

```cmd=
cd /home/ubuntu/Workspace/fabian/vllm_benchmark
source .venv-benchmark/bin/activate
chmod +x prepare-sharegpt.py
./prepare-sharegpt.py -n 50000 --min-chars 10 --max-chars 10000
```
![螢幕擷取畫面_2026-08-31_153225_1788161564289.png](/xdept/public/autoinsert/螢幕擷取畫面_2026-08-31_153225_1788161564289.png)

執行完畢後，會產生一個 **sharegpt_llm.json** 檔案

#### 前處理 ShareGPT4V(Image) 的資料
> 提前下載這10000張圖片，供VLM做使用
{.is-info}
```cmd=
cd /home/ubuntu/Workspace/fabian/vllm_benchmark
source .venv-benchmark/bin/activate
chmod +x prepare-sharegpt4v.py
./prepare-sharegpt4v.py -n 10000 --jobs 32
```
![螢幕擷取畫面_2026-08-31_163228_1788165168145.png](/xdept/public/autoinsert/螢幕擷取畫面_2026-08-31_163228_1788165168145.png)

執行完畢後，會產生一個 **sharegpt4v_coco.json** 檔案，以及，**images** 資料夾

### 運行 GuideLLM benchmark
#### 跑 LLM 模型 benchmark 測試
```cmd=
cd /home/ubuntu/Workspace/fabian/vllm_benchmark
chmod +x vllm-run.sh
./benchmark-run.sh LLM
```
![螢幕擷取畫面_2026-08-31_171626_1788167812070.png](/xdept/public/autoinsert/螢幕擷取畫面_2026-08-31_171626_1788167812070.png)
benchmark 運行的細部設置，可參考 benchmark-run-llm.yaml
```yaml=
spec:
  backend:
    kind: openai_http
    target: http://172.22.13.110:8000
    model: Qwen/Qwen3-0.6B
    request_format: /v1/chat/completions
    # ⚠️ 必設。不設的話模型可能陷入退化性重複迴圈，一路生到 context 上限
    #    （前一輪實測有請求吐出 32677 tokens、單筆吃掉 260 秒），
    #    整份統計的 mean 與吞吐量會全部被那一兩筆汙染。
    #    封頂 256 後單筆最長約 30ms + 256×6ms ≈ 1.6s，各併發等級才可比。
    max_tokens: 512
    extras:
      # body 內容會被 merge 進 HTTP request body，用來帶 sampling 參數。
      body:
        # 從源頭抑制重複迴圈，而不是只靠 max_tokens 硬砍。
        repetition_penalty: 1.05
  profile:
    kind: concurrent
    streams: [1, 5, 10]
    #streams: [1, 50, 100, 300, 500]
    # vLLM 第一批請求會吃到一次性冷啟動（CUDA graph / kernel 預熱）。
    # 前一輪 streams: 10 的頭 10 筆 TTFT 全是 ~3123ms，之後穩定在 ~30ms，
    # 佔了 50 筆樣本的 20%，把 mean TTFT 推到 588ms、p95 推到 3125ms。
    # 這段時間的請求照跑，但不列入統計。
    # 結構為 {percent, value, mode}。
    warmup:
      percent: 0.15

  # ⚠️ data 是一個「清單」。同時列出多個來源時 guidellm 會把它們一起載入並
  #    逐列配對，任何一個來源讀不到檔案就會整列被丟棄。
  #    以下兩個方案「只能啟用一個」，切換時務必把另一個完整註解掉，
  #    並同步改下方 data_column_mapper 的 text_column。
  data:
    # ── 方案 A：直接餵原始的 ShareGPT_V3（94,145 筆、672MB）────────────────
    #   優點是不必前處理，缺點是資料原封不動，要自己承受兩件事：
    #     1. conversations 是 [{from, value}, ...]，但 guidellm 的 text_column
    #        只吃字串（值會被送進 add_text_metrics 做 tokenize）。整份裡有 550 筆
    #        的 conversations 是空陣列 []，攤不平也轉不成字串，跑起來就會看到
    #            Skipping data row due to error:
    #            'list' object has no attribute 'split'
    #        （另有約 1,300 筆完全沒有 human 輪次，同樣是髒資料。）
    #        被跳掉的列會讓下面 samples 的 prompt 池往後多吃幾筆，
    #        前後兩次跑到的樣本邊界就對不齊了。
    #     2. 長度分佈極度偏斜：human 提問 median 只有 79 字元，p99 卻是 5,413，
    #        最長一筆有 394,465 字元（≈100K tokens）。單筆離群值就能吃掉整輪
    #        大半的 prefill，把 mean TTFT 和吞吐量整個汙染掉。
    #   只在「想看未過濾的原始分佈長什麼樣」時才用這案。
    #- kind: json_file
    #  path: ShareGPT_V3_unfiltered_cleaned_split.json
    #  load_kwargs:
    #    split: train

    # ── 方案 B（目前啟用）：prepare-sharegpt.py 預處理過的本地檔 ────────────
    #   先跑 ./prepare-sharegpt.py -n 1200 產出 sharegpt_llm.json。
    #   它會做三件事：取每段對話的第一個 human 輪攤平成字串欄位 question、
    #   濾掉空陣列與沒有 human 輪次的髒列、砍掉超過 16000 字元的離群 prompt。
    #   ⚠️ -n 要 >= 下面的 data_loader.samples，否則 prompt 池會不夠用。
    - kind: json_file
      path: sharegpt_llm.json
      load_kwargs:
        split: train

  data_column_mapper:
    kind: generative_column_mapper
    # 重要：只要有寫 column_mappings，就會「整組取代」內建的預設猜測名單，
    # 而不是合併。欄位名稱必須對應上方啟用的那個方案：
    column_mappings:
      # 方案 A → 原始檔的欄位名
      #text_column: conversations
      # 方案 B → prepare-sharegpt.py 的輸出欄位名
      text_column: question

  data_preprocessors:
    - kind: tool_calling_message_extractor
    # 純文字壓測其實用不到 encode_media（沒有 image/video 欄位可編碼），
    # 留著是為了跟 vlm yaml 的 pipeline 對齊，實際上是 no-op。
    - kind: encode_media

  data_loader:
    kind: pytorch
    # prompt 池要比 max_requests 大，避免重複送同一段 prompt 而吃到 prefix cache。
    # 設成 1000（>= max_requests 100），代表三個併發等級各自從同一組 prompt 取樣，
    # 工作量完全對齊。
    samples: 1000
    # 預設 shuffle: false + seed 42，確保每次跑到的是同一批 prompt，前後可比較。
    num_workers: 0

  constraints:
    # 每個併發等級各自套用一份，不是三個等級合計。
    #    所以延遲分佈可以直接對比，吞吐量也能自己驗算：
    #        tok/s = 該回合總 token ÷ 該回合實際耗時
    #    代價是每個等級的耗時不同（併發越低跑越久），這是刻意的。
    - kind: max_requests
      count: 100
    - kind: over_saturation
      mode: enforce
      # ShareGPT 的提問 median 只有 79 字元，prefill 很輕、TTFT 本來就低，
      # 門檻可以壓得比 vlm 那份緊。這裡先沿用 10 秒，觀察後再調。
      # 另外注意內建預設 min_seconds: 30 —— 回合要跑超過 30 秒這個偵測才會啟用，
      # 前一輪 streams: 10 只跑了 12.7 秒，等於整段完全沒生效。
      minimum_ttft: 10

  outputs:
    - kind: json
      path: results/llm.json
    - kind: yaml
      path: results/llm.yaml
    - kind: csv
      path: results/llm.csv
    - kind: html
      path: results/llm.html
    - kind: plot
      path: results/llm.png
```

#### 跑 VLM 模型 benchmark 測試
```cmd=
cd /home/ubuntu/Workspace/fabian/vllm_benchmark
chmod +x vllm-run.sh
./benchmark-run.sh VLM
```
![螢幕擷取畫面_2026-08-31_171019_1788167492352.png](/xdept/public/autoinsert/螢幕擷取畫面_2026-08-31_171019_1788167492352.png)
benchmark 運行的細部設置，可參考 benchmark-run-vlm.yaml
```yaml=
spec:
  backend:
    kind: openai_http
    target: http://172.22.13.110:8000
    # 必須與 GPU 主機上 `vllm serve <MODEL_TAG>` 的名稱完全一致。
    model: Qwen/Qwen3-VL-2B-Instruct
    # VLM 的圖片一律走 chat/completions 的 multimodal content 格式。
    # 這是 openai_http 的預設值，寫出來只是為了明示。
    request_format: /v1/chat/completions
    # ⚠️ 必設。不設的話模型可能陷入退化性重複迴圈，一路生到 context 上限
    #    （前一輪實測有請求吐出 32677 tokens、單筆吃掉 260 秒），
    #    整份統計的 mean 與吞吐量會全部被那一兩筆汙染。
    #    封頂 256 後單筆最長約 30ms + 256×6ms ≈ 1.6s，各併發等級才可比。
    max_tokens: 512
    extras:
      # body 內容會被 merge 進 HTTP request body，用來帶 sampling 參數。
      body:
        # 從源頭抑制重複迴圈，而不是只靠 max_tokens 硬砍。
        repetition_penalty: 1.05

  profile:
    kind: concurrent
    streams: [1, 5, 10]
    #streams: [1, 50, 100, 300, 500]
    # vLLM 第一批請求會吃到一次性冷啟動（CUDA graph / kernel 預熱）。
    # 前一輪 streams: 10 的頭 10 筆 TTFT 全是 ~3123ms，之後穩定在 ~30ms，
    # 佔了 50 筆樣本的 20%，把 mean TTFT 推到 588ms、p95 推到 3125ms。
    # 這段時間的請求照跑，但不列入統計。
    # 結構為 {percent, value, mode}。
    warmup:
      percent: 0.15

  # ⚠️ data 是一個「清單」。同時列出多個來源時 guidellm 會把它們一起載入並
  #    逐列配對，任何一個來源讀不到檔案就會整列被丟棄。
  #    以下三個方案「只能啟用一個」，切換時務必把其他兩個完整註解掉，
  #    並同步改下方 data_column_mapper 的欄位名稱。
  data:
    # ── 方案 A：HuggingFace 上「圖片已內嵌」的資料集 ───────────────────────
    #   圖片存在 parquet 內，datasets 會自動下載到 ~/.cache/huggingface，
    #   完全不必自己準備任何圖檔。搭配 text_column: question / image_column: image。
    # - kind: huggingface
    #   source: lmms-lab/MMBench_EN
    #   load_kwargs:
    #     split: test

    # ── 方案 B：ShareGPT4V-100K，真實照片 + 真實提問 ────────────
    #   ⚠️ 不能直接餵原始的 sharegpt4v_instruct_gpt4-vision_cap100k.json：
    #     1. 它的 conversations 是 [{from, value}, ...]，但 guidellm 的
    #        text_column 只吃字串（值會被送進 add_text_metrics 做 tokenize），
    #        沒有任何 preprocessor 會幫你把 ShareGPT 對話格式攤平。
    #     2. image 只是相對路徑字串，圖檔得自己備妥（encode_image 對本機路徑
    #        就是 PILImage.open()，相對路徑照 cwd 解析）。
    #   所以先跑 ./prepare-sharegpt4v.py -n 1200 產出下面這個檔：
    #   它會攤平成 {question, image 絕對路徑}，並抓好 COCO 子集的圖。
    - kind: json_file
      path: sharegpt4v_coco.json
      load_kwargs:
        split: train
  data_column_mapper:
    kind: generative_column_mapper
    # 重要：只要有寫 column_mappings，就會「整組取代」內建的預設猜測名單，
    # 而不是合併。所以 text_column 與 image_column 兩個都必須列出來，
    # 少寫 image_column 的話圖片會被直接忽略、退化成純文字壓測。
    column_mappings:
      text_column: question
      image_column: image

  data_preprocessors:
    - kind: tool_calling_message_extractor
    # encode_media 才是 VLM 真正生效的那一步：把 image 欄位（本機路徑 / URL /
    # bytes / PIL / HF Image）讀進來、縮放、轉成 base64 data URI。
    - kind: encode_media
      image_kwargs:
        # 把最長邊限制在 512px。強烈建議設定：Qwen-VL 這類動態解析度模型會依
        # 圖片大小決定 image token 數，不設限的話每筆請求的 prefill 量差異極大，
        # 併發之間就失去可比性。拿掉這行則使用原生解析度。
        max_size: 512
        # 其餘可用參數（皆為選填）：width / height（強制尺寸）、
        # max_width / max_height（分別限制）、
        # encode_type: base64（預設，由 client 編碼）或 url（只有輸入本身是
        # URL 時可用，改由 server 自己去抓圖，且此時不可縮放）。
        # 注意：這裡「不支援」format / quality，輸出固定是 JPEG。

  data_loader:
    kind: pytorch
    # prompt 池要比 max_requests 大，避免重複送同一張圖而吃到 prefix cache。
    # 必須 >= max_requests，否則 prompt 池會繞回頭、重複送同一張圖而吃到
    # prefix cache。設成跟 max_requests 一模一樣，代表三個併發等級各自完整
    # 跑過同一組 1000 張圖、每張剛好一次，工作量完全對齊。
    # （若擔心有請求重試造成繞回，可留一點餘裕改成 1200。）
    samples: 1000
    # 預設 shuffle: false + seed 42，確保每次跑到的是同一批圖，前後可比較。
    num_workers: 0

  constraints:
    # 每個併發等級各自套用一份，不是三個等級合計。
    #    所以延遲分佈可以直接對比，吞吐量也能自己驗算：
    #        tok/s = 該回合總 token ÷ 該回合實際耗時
    #    代價是每個等級的耗時不同（併發越低跑越久），這是刻意的。
    - kind: max_requests
      count: 100
    - kind: over_saturation
      mode: enforce
      # 視覺 prefill 本來就慢，門檻拉高避免誤判過載而提前中止。
      # 另外注意內建預設 min_seconds: 30 —— 回合要跑超過 30 秒這個偵測才會啟用，
      # 前一輪 streams: 10 只跑了 12.7 秒，等於整段完全沒生效。
      minimum_ttft: 10

  outputs:
    - kind: json
      path: results/vlm.json
    - kind: yaml
      path: results/vlm.yaml
    - kind: csv
      path: results/vlm.csv
    - kind: html
      path: results/vlm.html
    - kind: plot
      path: results/vlm.png
```