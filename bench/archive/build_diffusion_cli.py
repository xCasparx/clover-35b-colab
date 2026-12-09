"""编译官方的 llama-diffusion-cli 并跑同一提示，作为参考实现对照。

这是「其他实现的解法」——官方 examples/diffusion 的完整算法
（全序列解码 + 5 种算法 + 128 步）。
"""
import os
import re
import subprocess

SRC = "/tmp/src"
BUILD = "/tmp/src/build-diff"
BIN = f"{BUILD}/bin/llama-diffusion-cli"


def sh(c, t=3600, show=True):
    print("$", c[:120], flush=True)
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    if show and r.returncode != 0:
        print((r.stdout + r.stderr)[-1200:], flush=True)
    return r.returncode


if not os.path.exists(BIN):
    sh(f"cmake -S {SRC} -B {BUILD} -DGGML_CUDA=ON -DLLAMA_CURL=OFF "
       f"-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON")
    rc = sh(f"cmake --build {BUILD} -j$(nproc) --target llama-diffusion-cli")
    print("build rc =", rc, flush=True)
    if rc != 0 or not os.path.exists(BIN):
        print("编译失败或找不到二进制", flush=True)
        raise SystemExit(1)

LD = f"{BUILD}/bin:/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD

# 官方参数：块长 2（对齐我的配置），步数 4，置信度算法
for extra in ("--diffusion-block-length 2 --diffusion-steps 4",
              "--diffusion-block-length 8 --diffusion-steps 8"):
    cmd = (f"{BIN} -m /content/models/clover.gguf -ngl 99 -c 512 "
           f"-p Write_a_short_story_about_a_lighthouse_keeper -n 64 "
           f"--diffusion-algorithm 4 {extra} --no-warmup")
    try:
        r = subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True, timeout=1800)
    except Exception as e:
        print(f"{extra}: {e}", flush=True)
        continue
    out = r.stdout + r.stderr
    print(f"\n===== {extra} | rc={r.returncode} =====", flush=True)
    print(out[-900:], flush=True)

print("\nDIFFUSION_CLI_DONE", flush=True)
