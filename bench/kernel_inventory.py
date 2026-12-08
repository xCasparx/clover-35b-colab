"""decode 阶段的 kernel 清单：每个 kernel 被调用多少次。

目的：293 次 launch 里到底有哪些 kernel，哪些是融合候选。

用法（Colab，需要已部署）：
    python3 bench/kernel_inventory.py
"""
import os
import re
import subprocess

B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
N = 16          # decode 步数（少一点，profile 快）
PROMPT = "Hi"


def sh(c, t=1800):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, r.stdout + r.stderr


if not os.path.exists("/content/bd"):
    print("没有 /content/bd，先跑 redeploy.py")
    raise SystemExit(1)

sh("apt-get install -y -q nsight-systems-cli >/dev/null 2>&1 || true")

cmd = (f"nsys profile -o /content/ki --force-overwrite true --trace cuda "
       f"env LD_LIBRARY_PATH={LD} GGML_CUDA_DISABLE_GRAPHS=1 "
       f"/content/bd -m /content/models/clover.gguf -ngl 99 -c 4096 "
       f"-p {PROMPT} -n {N} --snapshot --block 2 --joint 0.50")
rc, out = sh(cmd)
m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, [\d.]+s, ([\d.]+) tok/s", out)
print("run:", m.group(0) if m else f"rc={rc}", flush=True)
if not m:
    print(out[-500:])
    raise SystemExit(1)
steps = int(m.group(3))

s = subprocess.run("nsys stats --report cuda_gpu_kern_sum --format csv /content/ki.nsys-rep",
                   shell=True, capture_output=True, text=True, timeout=600)

rows = []
for line in s.stdout.splitlines():
    # CSV 的最后一列是名字，可能含逗号 —— 前 8 个字段是数值
    f = line.split(",")
    if len(f) < 9:
        continue
    try:
        tot_ns = float(f[1]); inst = int(f[2]); avg = float(f[3])
    except ValueError:
        continue
    name = ",".join(f[8:]).strip()
    if not name or name == "Name":
        continue
    rows.append((inst, tot_ns, avg, name))

rows.sort(reverse=True)
total_inst = sum(r[0] for r in rows)
print(f"\n总 kernel 次数 {total_inst} / {steps} 步 = {total_inst/steps:.0f} 次/步", flush=True)
print(f"{'次数':>6} {'次/步':>6} {'avg us':>8}  名称", flush=True)
print("-" * 78, flush=True)
for inst, tot_ns, avg, name in rows[:22]:
    print(f"{inst:6d} {inst/steps:6.1f} {avg/1000:8.1f}  {name[:58]}", flush=True)
print("KERNEL_INVENTORY_DONE", flush=True)
