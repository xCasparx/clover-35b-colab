"""512 token 长测：steps=1（2 token/步）vs 阈值（~1 token/步）。

短测看不出问题，长测才暴露退化。同时统计「连续重复」作为质量指标
（4-gram 多样性对局部重复不敏感，昨天已经吃过亏）。
"""
import os
import re
import subprocess

BD = "/content/bd"
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
PROMPT = "Write_a_short_story_about_a_lighthouse_keeper"

env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"


def max_run(w):
    """最长连续相同词的长度 —— 重复退化的直接指标。"""
    best = cur = 1
    for i in range(1, len(w)):
        cur = cur + 1 if w[i] == w[i - 1] else 1
        best = max(best, cur)
    return best


for label, args in (("阈值(~1/步)", ["--block", "2"]),
                    ("steps=1(2/步)", ["--block", "2", "--steps", "1"])):
    cmd = [BD, "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", PROMPT, "-n", "512", "--snapshot"] + args
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    out, err = r.stdout, r.stderr
    toks = re.search(r"([\d.]+) tok/s", err)
    spb = re.search(r"steps/block: min \d+ p50 (\d+)", err)
    body = re.sub(r"</?think>", " ", out)
    w = body.split()
    print(f"\n===== {label} | {toks.group(1) if toks else '?'} tok/s | "
          f"p50={spb.group(1) if spb else '?'} | 词数 {len(w)} | "
          f"最长连续重复 {max_run(w)} =====", flush=True)
    print("HEAD:", " ".join(w[:22])[:140], flush=True)
    print("TAIL:", " ".join(w[-22:])[:140], flush=True)

print("\nLONG_COMPARE_DONE", flush=True)
