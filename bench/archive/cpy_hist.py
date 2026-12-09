"""CPY 节点直方图 —— 找出 1320 次/步的 dtype 转换到底来自哪里。

用法（Colab，一行）：
    python3 bench/cpy_hist.py
"""
import os
import re
import subprocess
from collections import Counter

B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"

if not os.path.exists("/content/bd"):
    print("/content/bd 不存在，先跑 redeploy.py")
    raise SystemExit(1)

env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_SCHED_DEBUG"] = "2"
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"

cmd = ["/content/bd", "-m", "/content/models/clover.gguf", "-ngl", "99",
       "-c", "4096", "-p", "Hi", "-n", "4", "--snapshot", "--block", "2"]
print("$", " ".join(cmd), flush=True)
r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
out = r.stdout + r.stderr
print("rc =", r.returncode, "| 输出", len(out), "字符", flush=True)

if r.returncode != 0:
    print(out[-800:], flush=True)
    raise SystemExit(1)

# 只统计最后一次 compute（-n 4 会有几次，全算也行 —— 看相对比例）
pat = re.compile(r"\(\s*CPY\):\s*([A-Za-z_][A-Za-z0-9_]*)-?\d*")
hits = pat.findall(out)
print(f"\nCPY 节点总数 {len(hits)}（-n 4 的累计）", flush=True)

if not hits:
    print("没匹配到 —— 打印含 CPY 的原始行：", flush=True)
    for line in out.splitlines():
        if "CPY" in line:
            print("  ", line[:120], flush=True)
    raise SystemExit(0)

print(f"\n{'次数':>6}  目标", flush=True)
print("-" * 50, flush=True)
for name, n in Counter(hits).most_common(12):
    print(f"{n:6d}  {name}", flush=True)

# 再按「类型对」统计：dump 里能看出是 view 还是普通张量
n_view = sum(1 for line in out.splitlines() if "( CPY)" in line and "(view)" in line)
n_all = sum(1 for line in out.splitlines() if "( CPY)" in line)
print(f"\n其中带 (view) 的：{n_view} / {n_all}", flush=True)
print("CPY_HIST_DONE", flush=True)
