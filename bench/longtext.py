"""长文本验证：同一个提示 512 token，纯 AR 基线 vs b16 preview+s2d2。

如果两者都在末尾退化 -> 模型的长程问题，不是解码器的。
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


for label, args in (("AR基线 b2", ["--block", "2"]),
                    ("b16 pv s2d2", ["--block", "16", "--preview", "--s2d2"])):
    cmd = [BD, "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", P, "-n", "512", "--snapshot"] + args
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    toks = re.search(r"([\d.]+) tok/s", r.stderr)
    body = re.sub(r"</?think>", " ", r.stdout)
    w = body.split()
    print(f"\n===== {label} | {toks.group(1) if toks else '?'} tok/s | "
          f"词数 {len(w)} | 最长连续重复 {max_run(w)} =====", flush=True)
    print("HEAD:", " ".join(w[:20])[:120], flush=True)
    print("MID :", " ".join(w[len(w)//2:len(w)//2+20])[:120], flush=True)
    print("TAIL:", " ".join(w[-20:])[:120], flush=True)

print("\nLONGTEXT_DONE", flush=True)
