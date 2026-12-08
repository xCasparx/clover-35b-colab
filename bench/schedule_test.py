"""固定调度 vs 阈值：能否救回大块？

官方 LLaDA 调度：每步提交 k = ceil(剩余 / 剩余步数)，mask 均匀下降。
之前用置信度阈值，可能一步提交 6/8，密度失衡导致退化。
"""
import os
import re
import subprocess

B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
PROMPT = "Write_a_short_story_about_a_lighthouse_keeper"

CASES = [
    (4, 2),   # 2 token/步 + 采样
    (8, 4),   # 2 token/步 + 采样
    (8, 8),   # 1 token/步 + 采样
    (16, 8),  # 2 token/步 + 采样
]


def diversity(txt):
    w = txt.split()
    if len(w) < 8:
        return 0.0
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(g)) / len(g)


for block, steps in CASES:
    cmd = ["/content/bd", "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", PROMPT, "-n", "256", "--snapshot", "--block", str(block)]
    if steps:
        cmd += ["--steps", str(steps)]
    cmd += ["--temp", os.environ.get("TEMP", "0.7")]
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    except Exception as e:
        print(f"block={block} steps={steps}: {e}", flush=True)
        continue
    out, err = r.stdout, r.stderr
    toks = re.search(r"([\d.]+) tok/s", err)
    spb = re.search(r"steps/block: min \d+ p50 (\d+) p90 (\d+)", err)
    body = re.sub(r"</?think>", " ", out)
    w = body.split()
    d = diversity(body)
    tag = "OK  " if d > 0.9 else "退化"
    print(f"{tag} block={block:2d} steps={steps or '-':>2} temp={os.environ.get(chr(84)+chr(69)+chr(77)+chr(80),chr(48)+chr(46)+chr(55))} | "
          f"{toks.group(1) if toks else '?':>6} tok/s | "
          f"p50={spb.group(1) if spb else '?'} p90={spb.group(2) if spb else '?'} | "
          f"多样性 {d:.3f} | {' '.join(w[-12:])[:90]}", flush=True)

print("\nSCHEDULE_TEST_DONE", flush=True)
