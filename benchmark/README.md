# 遠端 GPU 主機
```cmd=
cd ~/Workspace/fabian/vlm_benchmark
# 2. 把 uv 放進 PATH
source $HOME/.local/bin/env

# 3. 用「一般使用者」執行，不要加 sudo
./vllm-install.sh
```

驗證方式:
```cmd=
source .venv-llm-server/bin/activate && vllm --version && hf version
```

```cmd=
./vllm-run.sh Qwen/Qwen3-0.6B
```

# 跑 Benchmark Client 主機
```cmd=
cd ~/Workspace/fabian/vlm_benchmark
export PATH="$HOME/.local/bin:$PATH"
./benchmark-install.sh
```

# 資源監控
`benchmark-run.sh` 會自動同步跑 `benchmark-monitor.sh`，每 2 秒取樣一次
CPU / GPU 使用率、系統記憶體、顯示記憶體、GPU 功耗，寫到 `results/<timestamp>/system-monitor.csv`。
整理 summary 時再依每個併發等級的起訖時間切窗，換算成平均值與最大值寫進 `summary.csv`。

GPU 在另一台機器（跑 vLLM 的那台）時，要設 `MONITOR_SSH` 才量得到 GPU：
```cmd=
MONITOR_SSH=user@gpu-host ./benchmark-run.sh VLM
```

其他可調的環境變數與獨立用法：
```cmd=
MONITOR_INTERVAL=5 ./benchmark-run.sh LLM        # 改成 5 秒取樣一次
./benchmark-monitor.sh -i 2 results/probe.csv    # 不跑 benchmark，單獨監控
./benchmark-monitor.sh -h                        # 其餘選項（指定 GPU、輸出到 stdout）
```
