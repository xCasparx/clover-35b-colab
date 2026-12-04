import subprocess, time, json, urllib.request, os, random, string, statistics

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat")


def boot(extra):
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(3)
    log = open("/content/bench.log", "w")
    p = subprocess.Popen(
        [BIN, "-m", MODEL, "-ngl", "99", "-c", "8192", "--jinja", "--alias", "c",
         "--host", "127.0.0.1", "--port", "8890", "--no-warmup"] + extra,
        stdout=log, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
    for _ in range(90):
        time.sleep(2)
        try:
            urllib.request.urlopen("http://127.0.0.1:8890/health", timeout=2)
            return p
        except Exception:
            pass
    p.kill()
    return None


def call(n_words, npred, cache=True):
    words = ["".join(random.choices(string.ascii_lowercase, k=6)) for _ in range(n_words)]
    body = json.dumps({"prompt": " ".join(words), "n_predict": npred, "temperature": 0,
                       "cache_prompt": cache, "stream": False}).encode()
    r = urllib.request.Request("http://127.0.0.1:8890/completion", data=body,
                               headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=300).read())
    t = d.get("timings", {})
    return t.get("prompt_n", 0), t.get("prompt_ms", 0), t.get("predicted_n", 0), t.get("predicted_ms", 0)


BASE = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "2"]
print("ub      fwd32_ms   dec tok/s   R")
for ub in (32, 64, 128, 256, 512, 1024):
    p = boot(BASE + ["-ub", str(ub)])
    if not p:
        print(f"{ub:5d}   FAILED", flush=True)
        continue
    for _ in range(5):
        call(16, 8)
    v32 = [call(16, 1)[1] for _ in range(3)]          # ~55 token prompt
    dv = [call(16, 32) for _ in range(2)]
    dec = statistics.median([d[2] / max(d[3], 1) * 1000 for d in dv])
    step = 1000 / dec
    m32 = statistics.median(v32)
    print(f"{ub:5d}   {m32:8.0f}   {dec:8.1f}   {m32/step:6.2f}", flush=True)
    p.kill()
print("UB_DONE")
