"""证明长输出退化到底是谁的问题。

同一提示、同一代码路径，只改「每步提交几个」：
  A: block=2 阈值（每步 ~1 个）—— 如果 1024 token 仍连贯，模型没有长度上限
  B: block=2 steps=1（每步 2 个）—— 如果退化，就是并行提交导致的

如果 A 干净而 B 退化 -> 不是模型的性质，是解码策略的问题。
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
N = 1024


def max_run(w):
    best = cur = 1
    for i in range(1, len(w)):
        cur = cur + 1 if w[i] == w[i - 1] else 1
        best = max(best, cur)
    return best


for label, args in (("A 每步~1个(阈值)", ["--block", "2"]),
                    ("B 每步2个(steps=1)", ["--block", "2", "--steps", "1"])):
    cmd = [BD, "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", P, "-n", str(N), "--snapshot"] + args
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    toks = re.search(r"([\d.]+) tok/s", r.stderr)
    body = re.sub(r"</?think>", " ", r.stdout)
    w = body.split()
    print(f"\n===== {label} | {toks.group(1) if toks else '?'} tok/s | "
          f"词数 {len(w)} | 最长连续重复 {max_run(w)} =====", flush=True)
    print("HEAD :", " ".join(w[:16])[:110], flush=True)
    print("QUART:", " ".join(w[len(w)*3//4:len(w)*3//4+16])[:110], flush=True)
    print("TAIL :", " ".join(w[-16:])[:110], flush=True)

print("\nPROVE_LONG_DONE", flush=True)
