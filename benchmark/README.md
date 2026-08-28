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