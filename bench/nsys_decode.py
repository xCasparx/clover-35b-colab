"""decode 阶段的 kernel 剖析 —— 这是决定「重写哪个 kernel」的唯一依据。

设计要点：
  1. 用极短 prompt（~8 token）让 prefill 可以忽略，decode 跑 64 步
  2. 三种引擎各跑一次（默认 / FORCE_MMQ / FORCE_CUBLAS），对比哪些 kernel 变了
  3. 输出 top-15 kernel：次数、平均耗时、总耗时占比

用法（Colab）：
    !cd /tmp && curl -sL https://codeload.github.com/xCasparx/clover-35b-colab/tar.gz/refs/heads/main|tar xz && python3 clover-35b-colab-main/bench/nsys_decode.py
"""
import os
import re
import subprocess

B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
PROMPT = "Hello"          # 极短，prefill 可忽略
N = 64                    # decode 步数

RUNS = [
    ("default", ""),
    ("mmq", "GGML_CUDA_FORCE_MMQ=1 "),
    ("cublas", "GGML_CUDA_FORCE_CUBLAS=1 "),
]


def sh(c, t=1800):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, r.stdout + r.stderr


# 新会话里什么都没有 —— 先部署（模型 12.5GB + 头文件 + 编译），约 6 分钟
if not os.path.exists("/content/bds"):
    print("deploying first ...", flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    rc, out = sh(f"python3 {here}/redeploy.py", t=1800)
    print("deploy rc=", rc, out[-300:] if rc != 0 else "", flush=True)
    # redeploy 产出 /content/bd，这里要 /content/bds，直接复用
    if os.path.exists("/content/bd"):
        sh("cp /content/bd /content/bds")

subprocess.run("apt-get install -y -q nsight-systems-cli >/dev/null 2>&1 || true", shell=True)
print("nsys:", subprocess.run("which nsys", shell=True, capture_output=True, text=True).stdout.strip() or "MISSING",
      flush=True)

for tag, env in RUNS:
    cmd = (f"nsys profile -o /content/dec_{tag} --force-overwrite true --trace cuda "
           f"env LD_LIBRARY_PATH={LD} {env}/content/bds -m /content/models/clover.gguf "
           f"-ngl 99 -c 4096 -p \"{PROMPT}\" -n {N} --snapshot --block 2 --joint 0.50 --commit-at 99")
    rc, out = sh(cmd)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", out)
    print(f"\n===== {tag} | rc={rc} | {m.group(2) if m else '?'} tok/s =====", flush=True)
    if rc != 0:
        print(out[-400:], flush=True)
        continue
    s = subprocess.run(f"nsys stats --report cuda_gpu_kern_sum --format csv /content/dec_{tag}.nsys-rep",
                       shell=True, capture_output=True, text=True, timeout=600)
    rows = [l for l in s.stdout.splitlines() if l.count(",") >= 6 and "Name" not in l]
    total = 0.0
    parsed = []
    for l in rows:
        f = l.split(",")
        try:
            tot_ns = float(f[1]); inst = int(f[2]); avg = float(f[3])
        except ValueError:
            continue
        name = f[-1][:58]
        total += tot_ns
        parsed.append((tot_ns, inst, avg, name))
    parsed.sort(reverse=True)
    print(f"  {'total GPU':>10s} {total/1e6:8.1f} ms", flush=True)
    print(f"  {'%':>5s} {'inst':>6s} {'avg us':>7s}  name", flush=True)
    for tot_ns, inst, avg, name in parsed[:15]:
        print(f"  {100*tot_ns/total:5.1f} {inst:6d} {avg/1000:7.1f}  {name}", flush=True)
print("\nDEC_PROFILE_DONE")
