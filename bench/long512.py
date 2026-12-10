"""MiniPlus 512 token 长测：b2 / b4 / b8(rep2.0)。"""
import os, re, subprocess

BD = "/content/bd"
MP = "/content/models/miniplus.gguf"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
P = "Explain_the_difference_between_a_list_and_a_tuple_in_Python"


def max_run(w):
    best = cur = 1
    for i in range(1, len(w)):
        cur = cur + 1 if w[i] == w[i - 1] else 1
        best = max(best, cur)
    return best


for label, args in (("b3 默认", ["--block", "3"]),
                    ("b3 rep1.5", ["--block", "3", "--rep-pen", "1.5"]),
                    ("b3 joint.5", ["--block", "3", "--joint", "0.5"]),
                    ("b5 默认", ["--block", "5"])):
    cmd = [BD, "-m", MP, "-ngl", "99", "-c", "2048", "-p", P, "-n", "512", "--snapshot"] + args
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    t = re.search(r"([\d.]+) tok/s", r.stderr)
    spb = re.search(r"steps/block: min \d+ p50 (\d+)", r.stderr)
    body = re.sub(r"</?think>", " ", r.stdout)
    w = body.split()
    print(f"\n===== {label} | {t.group(1) if t else '?'} tok/s | p50={spb.group(1) if spb else '?'} | "
          f"词数 {len(w)} | 最长重复 {max_run(w)} =====", flush=True)
    print("HEAD:", " ".join(w[:16])[:100], flush=True)
    print("MID :", " ".join(w[len(w)//2:len(w)//2+16])[:100], flush=True)
    print("TAIL:", " ".join(w[-16:])[:100], flush=True)

print("\nLONG512_DONE", flush=True)
