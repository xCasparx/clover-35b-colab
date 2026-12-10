"""MiniPlus (3.41bpw) vs NanoPlus (~2.9bpw)：精度是否影响 BD 质量。"""
import os
import re
import subprocess

BD = "/content/bd"
LD = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
P = "Explain_the_difference_between_a_list_and_a_tuple_in_Python"
MP = "/content/models/miniplus.gguf"
NP = "/content/models/clover.gguf"

# 下载
if not os.path.exists(MP) or os.path.getsize(MP) < 13e9:
    url = ("https://huggingface.co/IsValorum/Clover-35B-A3B-Preview-APEX-I-MiniPlus-V2.1-GGUF"
           "/resolve/main/Clover-35B-A3B-Preview.APEX-I-MiniPlus-V2.1.gguf")
    for i in range(3):
        subprocess.run(f"curl -L --fail --retry 3 -C - -o {MP} '{url}'", shell=True)
        sz = os.path.getsize(MP) if os.path.exists(MP) else 0
        print(f"download try{i}: {sz/2**30:.2f} GiB", flush=True)
        if sz > 13e9:
            break
print(f"MiniPlus: {os.path.getsize(MP)/2**30:.2f} GiB", flush=True)


def max_run(w):
    best = cur = 1
    for i in range(1, len(w)):
        cur = cur + 1 if w[i] == w[i - 1] else 1
        best = max(best, cur)
    return best


for tag, model in (("MP", MP),):
    for blk, extra in (
            ("4", ["--joint", "0.5"]),
            ("4", ["--joint", "0.7"]),
            ("4", ["--floor", "0.9", "--joint", "1.0"]),
            ("8", ["--joint", "0.7"]),
            ("8", ["--floor", "0.9", "--joint", "1.0"]),
            ("2", ["--joint", "0.5"])):
        cmd = [BD, "-m", model, "-ngl", "99", "-c", "2048", "-p", P,
               "-n", "400", "--snapshot", "--block", blk] + extra
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        except Exception as e:
            print(f"{tag} b{blk} {extra}: {e}", flush=True); continue
        if "out of memory" in r.stderr.lower() or r.returncode != 0:
            print(f"{tag} b{blk} {extra}: FAILED ({r.returncode}) {r.stderr[-160:]}", flush=True)
            continue
        t = re.search(r"([\d.]+) tok/s", r.stderr)
        body = re.sub(r"</?think>", " ", r.stdout)
        w = body.split()
        lbl = f"{tag} b{blk}{' s1' if extra else ''}"
        print(f"{lbl:<16} | {t.group(1) if t else '?':>6} tok/s | 词数 {len(w):3d} | 最长重复 {max_run(w):3d}", flush=True)
        print(f"   TAIL: {' '.join(w[-13:])[:98]}", flush=True)

print("\nMINIPLUS_DONE", flush=True)
