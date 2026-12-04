import subprocess, os, re, time

COMMIT = "4838ffb0c8ade92f34d9157deea38d92758ab824"
SRC = "/content/lcpp"


def sh(cmd, timeout=3600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


print("=== 1. clone ===", flush=True)
if not os.path.isdir(SRC + "/.git"):
    subprocess.run(["rm", "-rf", SRC])
    ok = False
    for i in range(6):
        rc, out = sh(f"git clone -q https://github.com/ggml-org/llama.cpp {SRC}", 600)
        if os.path.isdir(SRC + "/.git"):
            ok = True
            break
        print(f"  clone retry {i}: {out[:120]}", flush=True)
        time.sleep(5)
    if not ok:
        raise SystemExit("clone failed")
rc, out = sh(f"cd {SRC} && git fetch -q --depth 1 origin {COMMIT} && git checkout -q FETCH_HEAD", 600)
print("  checkout rc=", rc, out[:200], flush=True)

print("=== 2. patch ===", flush=True)
p = SRC + "/ggml/src/ggml-cuda/gated-delta-net-mma.cu"
s = open(p).read()
before = s
s = (s.replace("__float22bfloat162_rn", "__float22half2_rn")
       .replace("__bfloat1622float2", "__half22float2")
       .replace("__float2bfloat16", "__float2half")
       .replace("__bfloat162float", "__half2float")
       .replace("nv_bfloat162", "half2")
       .replace("nv_bfloat16", "half"))
s = s.replace("|| a.n_tokens < 64 ||", "|| a.n_tokens < 16 ||")
s = s.replace(
    "if (!ampere_mma_available(info.cc) ||\n"
    "        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&\n"
    "         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {",
    "if (!turing_mma_available(info.cc) ||\n"
    "        (info.cc != GGML_CUDA_CC_TURING && info.cc != GGML_CUDA_CC_AMPERE_GA10X &&\n"
    "         info.cc != GGML_CUDA_CC_ADA_LOVELACE && info.cc != GGML_CUDA_CC_BLACKWELL &&\n"
    "         info.cc != GGML_CUDA_CC_GB10)) {")
open(p, "w").write(s)
print("  bfloat remaining:", s.count("bfloat"), "| turing guard:", "turing_mma_available" in s,
      "| n_tokens<16:", "a.n_tokens < 16" in s, flush=True)

print("=== 3. build (40min) ===", flush=True)
FLAGS = ("-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF "
         "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF "
         "-DCMAKE_BUILD_TYPE=Release")
rc, out = sh(f"cd {SRC} && cmake -S . -B build {FLAGS} > /content/cfg.log 2>&1; tail -3 /content/cfg.log", 1200)
print("  cfg rc=", rc, out[-300:], flush=True)
rc, out = sh(f"cd {SRC} && cmake --build build -j$(nproc) --target llama-server > /content/b1.log 2>&1", 3600)
print("  build rc=", rc, flush=True)
if rc != 0:
    print("  retry with NO_VMM", flush=True)
    sh(f"cd {SRC} && cmake -S . -B build {FLAGS} -DGGML_CUDA_NO_VMM=ON > /content/cfg2.log 2>&1", 1200)
    rc, out = sh(f"cd {SRC} && cmake --build build -j$(nproc) --target llama-server > /content/b2.log 2>&1", 3600)
    print("  build2 rc=", rc, flush=True)
if rc != 0:
    rc2, tail = sh("tail -25 /content/b1.log", 60)
    print("BUILD_FAILED\n" + tail, flush=True)
else:
    print("BUILD_OK", sh(f"ls -lh {SRC}/build/bin/llama-server", 60)[1], flush=True)
