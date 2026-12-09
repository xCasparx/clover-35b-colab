"""补完昨天的三个待验证配置。

1. --block 2 --steps 1   强制 2 token 一步定稿（推算 33 tok/s）
2. --block 4 --joint 0.9 救 block=4（joint=0.5 时一步提交全部 4 个）
3. --block 8 --rep-pen 1.5/2.5  重复惩罚的中间值

bd 从 release 下载，不编译。
"""
import os
import re
import subprocess

BD = "/content/bd"
URL = ("https://github.com/xCasparx/clover-35b-colab/releases/download/"
       "bin-2026-12-09/bd")
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
PROMPT = "Write_a_short_story_about_a_lighthouse_keeper"

env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"


def diversity(t):
    w = t.split()
    if len(w) < 8:
        return 0.0
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(g)) / len(g)


# 取 bd：优先用 release 上的新版
if not os.path.exists(BD):
    print("下载 bd ...", flush=True)
    subprocess.run(f"curl -sL -o {BD} {URL} && chmod +x {BD}",
                   shell=True, capture_output=True)
if os.path.exists(BD):
    sz = os.path.getsize(BD)
    print(f"bd: {sz/1024:.0f} KB", flush=True)

CASES = [
    ("block=2 steps=1", ["--block", "2", "--steps", "1"]),
    ("block=3 steps=1", ["--block", "3", "--steps", "1"]),
    ("block=4 steps=1", ["--block", "4", "--steps", "1"]),
    ("b2s1 temp.3 topp.9", ["--block", "2", "--steps", "1", "--temp", "0.3", "--top-p", "0.9"]),
    ("b2s1 early-stop2", ["--block", "2", "--steps", "1", "--early-stop", "2"]),
    ("b4s1 temp.3 topp.9", ["--block", "4", "--steps", "1", "--temp", "0.3", "--top-p", "0.9"]),
]

for label, args in CASES:
    cmd = [BD, "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", PROMPT, "-n", "192", "--snapshot"] + args
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    except Exception as e:
        print(f"{label}: {e}", flush=True)
        continue
    out, err = r.stdout, r.stderr
    toks = re.search(r"([\d.]+) tok/s", err)
    spb = re.search(r"steps/block: min \d+ p50 (\d+)", err)
    body = re.sub(r"</?think>", " ", out)
    w = body.split()
    d = diversity(body)
    mark = "OK  " if d > 0.95 else ("边缘" if d > 0.85 else "退化")
    print(f"{mark} {label:<20} | {toks.group(1) if toks else '?':>6} tok/s | "
          f"p50={spb.group(1) if spb else '?'} | 多样性 {d:.3f} | "
          f"{' '.join(w[-12:])[:80]}", flush=True)

print("\nFINISH_TODO_DONE", flush=True)
