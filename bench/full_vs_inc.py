"""全量重编（官方做法）vs 增量快照 —— 质量差在哪。

build_clover_coreset 按「整批 token 的专家质量聚合」决定保留哪些专家。
官方每步解码整条序列，我增量只解码块（2 个 token）——coreset 的样本量差很多。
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


def diversity(t):
    w = t.split()
    if len(w) < 8:
        return 0.0
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(g)) / len(g)


for block in (2, 8):
    for snap in (True, False):
        cmd = ["/content/bd", "-m", "/content/models/clover.gguf", "-ngl", "99",
               "-c", "4096", "-p", PROMPT, "-n", "64", "--block", str(block)]
        if snap:
            cmd.append("--snapshot")
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        except Exception as e:
            print(f"block={block} snap={snap}: {e}", flush=True)
            continue
        out, err = r.stdout, r.stderr
        toks = re.search(r"([\d.]+) tok/s", err)
        body = re.sub(r"</?think>", " ", out)
        w = body.split()
        d = diversity(body)
        tag = "好  " if d > 0.9 else "退化"
        print(f"{tag} block={block} {'快照' if snap else '全量'} | "
              f"{toks.group(1) if toks else '?':>6} tok/s | 多样性 {d:.3f} | "
              f"{' '.join(w[-14:])[:95]}", flush=True)

print("\nFULL_VS_INC_DONE", flush=True)
