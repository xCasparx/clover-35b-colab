"""前向成本随块大小的曲线 —— 决定 BD 能不能超过 AR。

核心问题：AR 是 1 forward/token（约 25.6ms），BD 是 1.5 forward/token。
BD 要赢，必须让「一次前向产出多个 token」，且边际成本足够低。

跑完会把结果下载到本机（files.download），同时打印。
"""
import os
import re
import subprocess

B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
OUT = "/content/fwd_curve.txt"

lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"

for block in (1, 2, 4, 8):
    cmd = ["/content/bd", "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", "Hi", "-n", "32", "--snapshot", "--block", str(block)]
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    except Exception as e:
        log(f"block={block}: 失败 {e}")
        continue
    err = r.stderr
    fwd = re.search(r"fwd ([\d.]+)", err)
    spb = re.search(r"steps/block: min (\d+) p50 (\d+) p90 (\d+) max (\d+)", err)
    toks = re.search(r"([\d.]+) tok/s", err)
    nblk = re.search(r"over (\d+) blocks", err)
    log(f"block={block:2d}  fwd={fwd.group(1) if fwd else '?':>6} ms  "
        f"p50={spb.group(2) if spb else '?':>2} steps  "
        f"{toks.group(1) if toks else '?':>6} tok/s  "
        f"blocks={nblk.group(1) if nblk else '?'}")

log("")
log("=== 推算 ===")
log("AR 基准：1 forward/token，约 25.6ms/token（39 tok/s）")
log("BD 的 forward/token = (p50 步数 + 1 次 refresh) / block")
log("")
log("如果 BD 能做到「1 步定稿 + 无 refresh」，则 forward/token = 1/block")

open(OUT, "w").write("\n".join(lines))
print("FWD_CURVE_DONE", flush=True)

try:
    from google.colab import files
    files.download(OUT)          # 下载到本机 ~/Downloads
    print("已触发下载", flush=True)
except Exception as e:
    print("下载失败:", e, flush=True)
