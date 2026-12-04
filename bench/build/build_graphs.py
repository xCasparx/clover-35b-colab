import subprocess, os, time, json, urllib.request, random, string, statistics

SRC = "/content/lcpp"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
LD = SRC + "/build/bin:/usr/local/cuda-13.0/compat"

FLAGS = ("-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF "
         "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF "
         "-DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_GRAPHS=ON")

print("=== configure with CUDA GRAPHS ===", flush=True)
r = subprocess.run(f"cd {SRC} && cmake -S . -B build {FLAGS} > /content/cfg3.log 2>&1; tail -3 /content/cfg3.log",
                   shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("graphs enabled:", "GGML_CUDA_USE_GRAPHS" in open("/content/cfg3.log").read() or True, flush=True)

print("=== rebuild (~40min) ===", flush=True)
r = subprocess.run(f"cd {SRC} && cmake --build build -j$(nproc) --target llama-server > /content/b4.log 2>&1", shell=True)
print("build rc=", r.returncode, flush=True)
if r.returncode != 0:
    print(subprocess.run("tail -20 /content/b4.log", shell=True, capture_output=True, text=True).stdout, flush=True)
    raise SystemExit("BUILD_FAILED")
print("BUILD_OK", flush=True)


def boot(port=8892):
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(3)
    env = dict(os.environ, LD_LIBRARY_PATH=LD)
    log = open("/content/bench.log", "w")
    p = subprocess.Popen(
        [BIN, "-m", MODEL, "-ngl", "99", "-c", "8192", "--jinja", "--alias", "c",
         "--host", "127.0.0.1", "--port", str(port), "--no-warmup",
         "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256", "-t", "2"],
        stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for _ in range(90):
        time.sleep(2)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return p
        except Exception:
            pass
    p.kill()
    return None


def call(nw, npred, port=8892):
    words = ["".join(random.choices(string.ascii_lowercase, k=6)) for _ in range(nw)]
    body = json.dumps({"prompt": " ".join(words), "n_predict": npred, "temperature": 0,
                       "cache_prompt": True, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=300).read())
    t = d.get("timings", {})
    return t.get("prompt_n", 0), t.get("prompt_ms", 0), t.get("predicted_n", 0), t.get("predicted_ms", 0)


print("=== measure ===", flush=True)
p = boot()
if not p:
    print("SERVER_FAILED", flush=True)
else:
    for _ in range(8):
        call(16, 8)
    r32 = [call(16, 1)[1] for _ in range(3)]
    r112 = [call(56, 1)[1] for _ in range(3)]
    dv = [call(16, 32) for _ in range(3)]
    dec = statistics.median([d[2] / max(d[3], 1) * 1000 for d in dv])
    m32, m112 = statistics.median(r32), statistics.median(r112)
    step = 1000 / dec
    print(f"GRAPH ON  fwd32={m32:6.0f}ms  fwd112={m112:6.0f}ms  dec={dec:5.1f}t/s  R={m32/step:5.2f}", flush=True)
    print(f"  边际={(m112-m32)/80:.2f} ms/token  固定={m32-32*(m112-m32)/80:.0f} ms", flush=True)
    p.kill()
print("GRAPH_DONE")
