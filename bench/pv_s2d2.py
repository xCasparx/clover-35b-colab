"""preview + s2d2：BD 草稿（块内双向）+ AR 验证（因果）。

质量由验证器保证（只接受与 AR argmax 一致的前缀），
所以理论上不会出现大块乱码。测 400 token 的可靠性和接受率。
"""
import os
import re
import subprocess

BD = "/content/bd"
LD = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
P = "def_quicksort_arr"

CASES = [
    ("b2 基线", ["--block", "2"]),
    ("b8 pv s2d2", ["--block", "8", "--preview", "--s2d2"]),
    ("b16 pv s2d2", ["--block", "16", "--preview", "--s2d2"]),
    ("b16 pv s2d2 ds2", ["--block", "16", "--preview", "--s2d2", "--draft-steps", "2"]),
]

for label, args in CASES:
    cmd = [BD, "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", P, "-n", "400", "--snapshot"] + args
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    except Exception as e:
        print(f"{label}: {e}", flush=True)
        continue
    toks = re.search(r"([\d.]+) tok/s", r.stderr)
    spb = re.search(r"steps/block: min \d+ p50 (\d+)", r.stderr)
    body = re.sub(r"</?think>", " ", r.stdout)
    w = body.split()
    print(f"{label:<18} | {toks.group(1) if toks else '?':>6} tok/s | "
          f"p50={spb.group(1) if spb else '?'} | 词数 {len(w)}", flush=True)
    print(f"   HEAD: {' '.join(w[:18])[:110]}", flush=True)
    print(f"   TAIL: {' '.join(w[-18:])[:110]}", flush=True)

print("\nPV_S2D2_DONE", flush=True)
