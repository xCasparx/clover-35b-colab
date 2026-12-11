import subprocess, os, time, re

def sh(c, t=3600, quiet=True):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)

B = "/content/cs2/build/bin"
os.makedirs(B, exist_ok=True)

print("[1] binary", flush=True)
if not os.path.exists(f"{B}/llama-server"):
    sh("curl -sL --retry 5 --retry-all-errors -o /tmp/b.tgz "
       "https://github.com/xCasparx/clover-35b-colab/releases/download/bin-t4-graphs/clover-bin-t4-graphs.tar.gz", 900)
    sh(f"tar xzf /tmp/b.tgz -C {B}")
print("   ", sh(f"ls {B} | wc -l")[1].strip(), "files", flush=True)

print("[2] model 13.7GB (MiniPlus)", flush=True)
os.makedirs("/content/models", exist_ok=True)
G = ("https://huggingface.co/IsValorum/Clover-35B-A3B-Preview-APEX-I-MiniPlus-V2.1-GGUF"
     "/resolve/main/Clover-35B-A3B-Preview.APEX-I-MiniPlus-V2.1.gguf")
if not os.path.exists("/content/models/clover.gguf") or os.path.getsize("/content/models/clover.gguf") < 13.5e9:
    for i in range(3):
        sh(f"curl -L --fail --retry 3 -C - -o /content/models/clover.gguf '{G}'", 3600)
        sz = os.path.getsize("/content/models/clover.gguf") if os.path.exists("/content/models/clover.gguf") else 0
        print(f"   try{i}: {sz/2**30:.2f} GiB", flush=True)
        if sz > 12e9:
            break

print("[3] sources", flush=True)
# llama.cpp 头文件
if not os.path.exists("/tmp/src/ggml/include/ggml.h"):
    sh("curl -sL --max-time 300 -o /tmp/src.tgz "
       "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/4838ffb0c8ade92f34d9157deea38d92758ab824", 400)
    sh("rm -rf /tmp/src && mkdir -p /tmp/src && tar xzf /tmp/src.tgz -C /tmp/src --strip-components=1")
print("    headers:", sh("ls /tmp/src/ggml/include/*.h 2>/dev/null | wc -l")[1].strip(), flush=True)
# 仓库（含已修复的 bd.cpp）
if not os.path.exists("/tmp/repo/app/bd.cpp"):
    sh("curl -sL --max-time 200 -o /tmp/repo.tgz "
       "https://codeload.github.com/xCasparx/clover-35b-colab/tar.gz/refs/heads/main", 300)
    sh("rm -rf /tmp/repo && mkdir -p /tmp/repo && tar xzf /tmp/repo.tgz -C /tmp/repo --strip-components=1")
print("    bd.cpp:", sh("wc -c /tmp/repo/app/bd.cpp 2>/dev/null")[1].strip(), flush=True)

print("[4] build", flush=True)
# 编译选项：BD_FAST=1 时加 -ffast-math（cpu-logit 13.2 -> 7.3ms，端到端 +1.6%，质量待验证）
CFLAGS = os.environ.get("BD_CFLAGS", "-O3 -march=native")
rc, out = sh(f"g++ {CFLAGS} -std=c++17 /tmp/repo/app/bd.cpp -I/tmp/src/ggml/include -I/tmp/src/include "
             f"-L{B} -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,{B} -o /content/bd", 600)
print("    rc=", rc, "OK" if rc == 0 else out[-500:], flush=True)

print("[5] quality: 512 tok, block 2 vs 3（-c 2048，4096 会 OOM）", flush=True)
LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
for blk in (2, 3):
    r = subprocess.run(f"LD_LIBRARY_PATH={LD} /content/bd -m /content/models/clover.gguf -ngl 99 "
                       f"-c 2048 -p \"{P}\" -n 512 --snapshot --block {blk}",
                       shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", r.stderr)
    t = r.stdout.strip()
    print(f"\n===== block={blk} =====", flush=True)
    print(m.group(0) if m else "FAILED", flush=True)
    print("chars:", len(t), flush=True)
    print("HEAD:", t[:240].replace("\n", " "), flush=True)
    print("TAIL:", t[-240:].replace("\n", " "), flush=True)
print("QUALITY_DONE")
