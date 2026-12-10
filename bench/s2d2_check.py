"""s2d2 验证器修复后的检查：接受率、速度、输出质量。"""
import os
import re
import subprocess

BD = "/content/bd"
LD = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
env["BD_VERIFY_DEBUG"] = "1"
P = "Explain_the_difference_between_a_list_and_a_tuple_in_Python"

for label, args in (("b8 exact", ["--block", "8", "--s2d2"]),
                    ("b8 阈值", ["--block", "8", "--s2d2", "--accept-threshold"]),
                    ("b16 阈值", ["--block", "16", "--s2d2", "--accept-threshold"]),
                    ("b32 阈值", ["--block", "32", "--s2d2", "--accept-threshold"])):
    cmd = [BD, "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", P, "-n", "256", "--snapshot"] + args
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    vs = [l for l in r.stderr.splitlines() if l.startswith("[v]")]
    match = sum(1 for l in vs if l.endswith("accept"))
    toks = re.search(r"([\d.]+) tok/s", r.stderr)
    body = re.sub(r"</?think>", " ", r.stdout)
    w = body.split()
    print(f"\n===== {label} | {toks.group(1) if toks else '?'} tok/s | "
          f"验证 {len(vs)} 次，接受 {match} 次 | 词数 {len(w)} =====", flush=True)
    print("HEAD:", " ".join(w[:18])[:105], flush=True)
    print("TAIL:", " ".join(w[-18:])[:105], flush=True)
    if vs:
        print("前 4 条比对:", " | ".join(vs[:4])[:160], flush=True)

print("\nS2D2_CHECK_DONE", flush=True)
