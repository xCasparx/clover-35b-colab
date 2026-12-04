import subprocess, time, json, urllib.request, os, random, string, statistics

OLD = "/content/cs2/build/bin/llama-server"
NEW = "/content/lcpp/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
LD = "/content/lcpp/build/bin:/content/cs2/build/bin:/usr/local/cuda-13.0/compat"


def boot(binary, extra, port=8891):
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(3)
    env = dict(os.environ, LD_LIBRARY_PATH=LD)
    log = open("/content/bench.log", "w")
    p = subprocess.Popen(
        [binary, "-m", MODEL, "-ngl", "99", "-c", "8192", "--jinja", "--alias", "c",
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


def call(n_words, npred, port=8891):
    words = ["".join(random.choices(string.ascii_lowercase, k=6)) for _ in range(n_words)]
    body = json.dumps({"prompt": " ".join(words), "n_predict": npred, "temperature": 0,
                       "cache_prompt": True, "stream": False}).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                               headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=300).read())
    t = d.get("timings", {})
    return t.get("prompt_n", 0), t.get("prompt_ms", 0), t.get("predicted_n", 0), t.get("predicted_ms", 0)


ARGS = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256", "-t", "2"]

for label, binary in (("OLD (bf16, serial)", OLD), ("NEW (fp16, chunked)", NEW)):
    if not os.path.exists(binary):
        print(f"{label}: binary missing", flush=True)
        continue
    p = boot(binary, ARGS)
    if not p:
        print(f"{label}: FAILED to start", flush=True)
        continue
    for _ in range(6):
        call(16, 8)
    r32 = [call(16, 1)[1] for _ in range(3)]
    r112 = [call(56, 1)[1] for _ in range(2)]
    dv = [call(16, 32) for _ in range(2)]
    dec = statistics.median([d[2] / max(d[3], 1) * 1000 for d in dv])
    step = 1000 / dec
    m32 = statistics.median(r32)
    m112 = statistics.median(r112)
    print(f"{label:22s} fwd32={m32:6.0f}ms  fwd112={m112:6.0f}ms  dec={dec:5.1f}t/s  R={m32/step:5.2f}", flush=True)
    p.kill()

print("AB_DONE")
