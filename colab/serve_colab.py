"""在 Colab 上启动 llama-server（可反复调用，参数从环境变量读）。"""
import os
import subprocess
import time

CTX = os.environ.get("CLOVER_CTX", "8192")
EXTRA = os.environ.get("CLOVER_EXTRA", "")
BIN = "/content/llama.cpp/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"

cmd = (
    f"pkill -f llama-server 2>/dev/null; sleep 2; "
    f"cd /content && nohup {BIN} -m {MODEL} "
    f"-ngl 99 -c {CTX} -fa on --jinja --alias Clover-35B-A3B "
    f"--host 127.0.0.1 --port 8080 -t $(nproc) --no-warmup {EXTRA} "
    f"> /content/server.log 2>&1 & echo started"
)
print(subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip())

# 等模型加载
for i in range(40):
    time.sleep(3)
    r = subprocess.run("curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8080/health",
                       shell=True, capture_output=True, text=True).stdout.strip()
    if r == "200":
        print(f"READY after ~{3*(i+1)}s")
        break
    if r == "503":
        print(f"  loading… {3*(i+1)}s")
    elif i % 3 == 0:
        print(f"  wait {3*(i+1)}s (code={r})")

log = open("/content/server.log", errors="replace").read()
print("\n---- server.log tail ----")
print("\n".join(log.splitlines()[-18:]))
print("\n---- vram ----")
print(subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout)
