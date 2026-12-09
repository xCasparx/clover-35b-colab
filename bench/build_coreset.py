"""重编 llama.cpp：强制启用 coreset（GGUF 缺这个键，loader 也从不读它）。

假设：coreset 让整块共享一个专家集合；缺了它，块内各位置路由到不同专家 ->
预测不一致 -> 退化。AR 一次只 1 个位置，所以不受影响。
"""
import os
import re
import shutil
import subprocess

SRC = "/tmp/src"
BUILD = "/tmp/src/build-coreset"
DEST = "/content/cs2/build/bin"


def sh(c, t=3600, show=True):
    print("$", c[:110], flush=True)
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    if show and r.returncode != 0:
        print((r.stdout + r.stderr)[-1500:], flush=True)
    return r.returncode, r.stdout + r.stderr


# 1) 打补丁：去掉 hparams.clover_coreset 条件
p = f"{SRC}/src/models/clover-moe.cpp"
s = open(p).read()
old = "if (!cparams.causal_attn && hparams.clover_coreset) {"
if old in s:
    s = s.replace(old, "if (!cparams.causal_attn) {   // 强制启用 coreset（原条件永不成立）")
    open(p, "w").write(s)
    print("patched: coreset 强制启用", flush=True)
else:
    print("已经打过补丁或找不到原条件", flush=True)

# 2) 编译
if not os.path.exists(f"{BUILD}/bin/libllama.so"):
    sh(f"cmake -S {SRC} -B {BUILD} -DGGML_CUDA=ON -DLLAMA_CURL=OFF "
       f"-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON")
    rc, out = sh(f"cmake --build {BUILD} -j$(nproc) --target llama")
    print("build rc =", rc, flush=True)
    if rc != 0:
        raise SystemExit(1)

# 3) 安装
n = 0
for f in os.listdir(f"{BUILD}/bin"):
    if f.endswith(".so") or ".so." in f:
        shutil.copy2(f"{BUILD}/bin/{f}", f"{DEST}/{f}")
        n += 1
print(f"copied {n} libs", flush=True)

# 4) 测试
LD = f"{DEST}:/usr/local/cuda-13.0/compat"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LD
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
P = "Write_a_short_story_about_a_lighthouse_keeper"

for blk in (2, 8, 32):
    cmd = ["/content/bd", "-m", "/content/models/clover.gguf", "-ngl", "99",
           "-c", "4096", "-p", P, "-n", "192", "--snapshot", "--block", str(blk)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    toks = re.search(r"([\d.]+) tok/s", r.stderr)
    body = re.sub(r"</?think>", " ", r.stdout)
    w = body.split()
    print(f"block={blk:2d} | {toks.group(1) if toks else '?':>6} tok/s | "
          f"{' '.join(w[-14:])[:95]}", flush=True)

print("CORESET_DONE", flush=True)
