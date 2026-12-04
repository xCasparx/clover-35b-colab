import subprocess, time, json, urllib.request, os, random, string, statistics
from concurrent.futures import ThreadPoolExecutor

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
BASEENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat")


def boot(extra, env_extra=None, port=8890):
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(3)
    log = open("/content/bench.log", "w")
    env = dict(BASEENV)
    if env_extra:
        env.update(env_extra)
    p = subprocess.Popen(
        [BIN, "-m", MODEL, "-ngl", "99", "-c", "8192", "--jinja", "--alias", "c",
         "--host", "127.0.0.1", "--port", str(port), "--no-warmup"] + extra,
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


def gen(port=8890, npred=24):
    words = ["".join(random.choices(string.ascii_lowercase, k=6)) for _ in range(12)]
    body = json.dumps({"prompt": " ".join(words), "n_predict": npred, "temperature": 0,
                       "cache_prompt": False, "stream": False}).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                               headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=300).read())
    t = d.get("timings", {})
    return t.get("predicted_n", 0), t.get("predicted_ms", 0)


BASE = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256", "-t", "2"]

# 1) 单流基线
p = boot(BASE)
for _ in range(4):
    gen(npred=8)
v = [gen() for _ in range(3)]
single = statistics.median([a / max(b, 1) * 1000 for a, b in v])
print(f"single stream      : {single:6.1f} tok/s", flush=True)
p.kill()

# 2) 并发 4 路（-np 4）
p = boot(BASE + ["-np", "4", "--cont-batching"])
for _ in range(4):
    gen(npred=8)
t0 = time.time()
with ThreadPoolExecutor(max_workers=4) as ex:
    res = list(ex.map(lambda _: gen(), range(4)))
wall = time.time() - t0
tot = sum(r[0] for r in res)
print(f"4 concurrent (-np4): {tot/wall:6.1f} tok/s aggregate  (wall {wall:.2f}s, {tot} tok)", flush=True)
p.kill()

# 3) CUDA graphs 环境变量
for envname in ("GGML_CUDA_USE_GRAPHS", "GGML_CUDA_GRAPHS"):
    p = boot(BASE, env_extra={envname: "1"})
    if not p:
        print(f"{envname:18s}: FAILED", flush=True)
        continue
    for _ in range(4):
        gen(npred=8)
    v = [gen() for _ in range(3)]
    r = statistics.median([a / max(b, 1) * 1000 for a, b in v])
    print(f"{envname:18s}: {r:6.1f} tok/s", flush=True)
    p.kill()

print("PROBE5_DONE")
