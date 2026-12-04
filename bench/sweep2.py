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
    pp_n, pp_ms = t.get("prompt_n", 0), t.get("prompt_ms", 0)
    p.kill()
    return dec, pp_ms, pp_n


BASE = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024"]
CONFIGS = [("t=1", BASE + ["-t", "1"]), ("t=2", BASE + ["-t", "2"]),
           ("t=3", BASE + ["-t", "3"]), ("t=4", BASE + ["-t", "4"])]

print("cfg     dec tok/s   fwd_ms(32tok)   R")
for name, extra in CONFIGS:
    r = bench(extra)
    if not r:
        print(f"{name:6s} FAILED", flush=True)
        continue
    dec, pp_ms, pp_n = r
    step = 1000 / dec
    print(f"{name:6s} {dec:8.1f}   {pp_ms:10.0f}     {pp_ms/step:6.2f}", flush=True)
print("SWEEP2_DONE")
