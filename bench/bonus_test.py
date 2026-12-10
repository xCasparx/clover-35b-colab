"""bonus 机制的效果：块的第 0 位放上一轮被拒位置的预测（真实 token）。

对比基准（昨天的数据，无 bonus）：
  b2 阈值 1024 token -> 608 词连贯
  b2 steps=1 1024   -> 292 词退化
"""
import os
import re
import subprocess

BD = "/content/bd"
LD = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
P = "Explain_the_difference_between_a_list_and_a_tuple_in_Python"


def max_run(w):
    best = cur = 1
    for i in range(1, len(w)):
        cur = cur + 1 if w[i] == w[i - 1] else 1
        best = max(best, cur)
    return best


CASES = [
    ("b8 pv s1", ["--block", "8", "--preview", "--steps", "1"]),
    ("b16 pv s1", ["--block", "16", "--preview", "--steps", "1"]),
    ("b16 pv 阈值", ["--block", "16", "--preview"]),
    ("b32 pv 阈值", ["--block", "32", "--preview"]),
]

for label, args in CASES:
    cmd = [BD, "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", P, "-n", "512", "--snapshot"] + args
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    except Exception as e:
        print(f"{label}: {e}", flush=True); continue
    toks = re.search(r"([\d.]+) tok/s", r.stderr)
    spb = re.search(r"steps/block: min \d+ p50 (\d+)", r.stderr)
    body = re.sub(r"</?think>", " ", r.stdout)
    w = body.split()
    print(f"{label:<12} | {toks.group(1) if toks else '?':>6} tok/s | "
          f"p50={spb.group(1) if spb else '?'} | 词数 {len(w):3d} | 最长重复 {max_run(w)}", flush=True)
    print(f"   TAIL: {' '.join(w[-16:])[:105]}", flush=True)

print("\nBONUS_TEST_DONE", flush=True)
