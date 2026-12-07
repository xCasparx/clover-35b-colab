"""在 Colab 上重编 llama.cpp（带补丁）并测速。

大约 15~25 分钟（T4 上 40 层 MoE 的 ggml-cuda 编译很慢）。
只在需要改 llama.cpp 时用；改 bd.cpp 不需要它。
"""
import os
import subprocess
import sys

SRC = "/tmp/src"
BUILD = "/tmp/src/build"
OUT = "/content/cs2/build/bin"


def sh(c, t=3600, show=True):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    if show and r.returncode != 0:
        print((r.stdout + r.stderr)[-1500:], flush=True)
    return r.returncode


if not os.path.isdir(SRC):
    print("没有 /tmp/src，先跑 redeploy.py 拉源码")
    sys.exit(1)

# 1) 应用补丁
HERE    = os.path.dirname(os.path.abspath(__file__))
PATCH   = os.path.join(HERE, "..", "patches", "0003-graph-reuse-mask.py")
rc = sh(f"python3 {PATCH} {SRC}")
if rc != 0:
    sys.exit(1)

# 2) 配置（只编 CUDA backend，关掉用不到的）
if not os.path.isdir(BUILD):
    sh(f"cmake -S {SRC} -B {BUILD} -DGGML_CUDA=ON -DGGML_NATIVE=ON "
       f"-DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON")

# 3) 增量编译
rc = sh(f"cmake --build {BUILD} -j$(nproc) --target llama ggml")
print("build rc =", rc, flush=True)
if rc != 0:
    sys.exit(1)

# 4) 拷到 bd 用的目录
sh(f"cp -a {BUILD}/bin/libllama* {BUILD}/bin/libggml* {OUT}/ 2>/dev/null || true")

# 5) 测速对比
LD = f"{OUT}:/usr/local/cuda-13.0/compat"
for tag, env in (("默认(图会重捕获)", ""), ("禁用 graph", "GGML_CUDA_DISABLE_GRAPHS=1 ")):
    r = subprocess.run(
        f"env LD_LIBRARY_PATH={LD} {env}/content/bdn -m /content/models/clover.gguf "
        f"-ngl 99 -c 4096 -p Hi -n 128 --snapshot --block 2",
        shell=True, capture_output=True, text=True, timeout=1800)
    import re
    m = re.search(r"n_reused=(\d+) / n_p_eval=(\d+)|(\d+\.\d+) tok/s", r.stderr)
    n = re.search(r"n_reused=(\d+)", r.stderr)
    t = re.search(r"([\d.]+) tok/s", r.stderr)
    print(f"{tag}: {t.group(1) if t else '?'} tok/s | n_reused={n.group(1) if n else '?'}", flush=True)
print("REBUILD_DONE")
