"""块大小 x 质量 x 速度 —— 找出「又快又不退化」的最优块。

之前 block=8 被判退化，但那是在加 --logits-all / 禁 graph 之前。
现在必须重测：block=2/4/8/16 各跑 256 token，看字符数、多样性、结尾。
"""
import os
import re
import subprocess
from collections import Counter

B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"

PROMPT = "Write_a_short_story_about_a_lighthouse_keeper"


def diversity(txt):
    w = txt.split()
    if len(w) < 8:
        return 0.0
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(g)) / len(g)


RG = os.environ.get("RG", "0")   # 1 = 开启 rep-guard
for block in (4, 8, 16):
    cmd = ["/content/bd", "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", PROMPT, "-n", "256", "--snapshot", "--block", str(block),
           "--rep-guard", RG]
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    except Exception as e:
        print(f"block={block}: {e}", flush=True)
        continue
    out, err = r.stdout, r.stderr
    toks = re.search(r"([\d.]+) tok/s", err)
    fwd = re.search(r"fwd ([\d.]+)", err)
    spb = re.search(r"steps/block: min \d+ p50 (\d+)", err)
    # 去掉 <think> 之类的标记
    body = re.sub(r"</?think>", " ", out)
    w = body.split()
    tail = " ".join(w[-18:]) if w else "(空)"
    print(f"\n===== block={block} rep_guard={RG} | {toks.group(1) if toks else '?'} tok/s | "
          f"fwd {fwd.group(1) if fwd else '?'} ms | p50 {spb.group(1) if spb else '?'} steps =====", flush=True)
    print(f"  字符 {len(body)} | 词 {len(w)} | 4-gram 多样性 {diversity(body):.3f}", flush=True)
    print(f"  TAIL: {tail[:160]}", flush=True)

print("\nBLOCK_QUALITY_DONE", flush=True)
