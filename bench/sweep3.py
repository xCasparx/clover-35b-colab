import subprocess, time, json, urllib.request, os

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat")
PROMPT = ("Machine learning models learn patterns from data and generalize to new examples. " * 8)


def bench(extra, port=8890):
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(3)
    log = open("/content/bench.log", "w")
    p = subprocess.Popen(
        [BIN, "-m", MODEL, "-ngl", "99", "-c", "4096", "--jinja", "--alias", "c",
         "--host", "127.0.0.1", "--port", str(port), "--no-warmup"] + extra,
        stdout=log, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
    ok = False
    for _ in range(90):
        time.sleep(2)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            ok = True
            break
        except Exception:
            pass
    if not ok:
        p.kill()
        return None

    def call(n):
        body = json.dumps({"prompt": PROMPT, "n_predict": n, "temperature": 0,
                           "cache_prompt": False, "stream": False}).encode()
        r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                   headers={"Content-Type": "application/json"})
        d = json.loads(urllib.request.urlopen(r, timeout=300).read())
        return d.get("timings", {})

    call(4)
    t = call(32)
    pn, pm = t.get("predicted_n", 0), t.get("predicted_ms", 1)
    dec = pn / max(pm, 1) * 1000
    p.kill()
    return dec


REF = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024", "-t", "2"]
CONFIGS = [
    ("ref", REF),
    ("fa off", ["-fa", "off", "-t", "2"]),
    ("no-mmap", REF + ["--no-mmap"]),
    ("ub 2048", ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "2048", "-t", "2"]),
    ("ctx 2048", ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024", "-t", "2", "-c", "2048"]),
]

print("cfg        dec tok/s")
for name, extra in CONFIGS:
    r = bench(extra)
    print(f"{name:10s} {r:8.1f}" if r else f"{name:10s} FAILED", flush=True)
print("SWEEP3_DONE")
