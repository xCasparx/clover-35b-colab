import subprocess, time, json, urllib.request, os, re, statistics

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat",
           GGML_SCHED_DEBUG="2")


def run(ctx, port=8893):
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(3)
    logf = f"/content/s_{ctx}.log"
    p = subprocess.Popen(
        [BIN, "-m", MODEL, "-ngl", "99", "-c", str(ctx), "--jinja", "--alias", "c",
         "--host", "127.0.0.1", "--port", str(port), "--no-warmup",
         "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "2", "-lv", "4"],
        stdout=open(logf, "w"), stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
    ok = False
    for _ in range(120):
        time.sleep(2)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            ok = True
            break
        except Exception:
            pass
    if not ok:
        return None
    log = open(logf, errors="replace").read()
    cpu = re.search(r"CPU_Mapped model buffer size\s*=\s*([\d.]+) MiB", log)
    gpu = re.search(r"CUDA0 model buffer size\s*=\s*([\d.]+) MiB", log)
    spl = re.search(r"splits = (\d+)", log)

    def gen(n):
        body = json.dumps({"prompt": "the quick brown fox jumps over the lazy dog while models learn patterns",
                           "n_predict": n, "temperature": 0, "cache_prompt": False, "stream": False}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                     headers={"Content-Type": "application/json"})
        d = json.loads(urllib.request.urlopen(req, timeout=600).read())
        t = d.get("timings", {})
        return t.get("predicted_n", 0) / max(t.get("predicted_ms", 1), 1) * 1000

    gen(8)
    v = [gen(32) for _ in range(3)]
    p.kill()
    return (cpu.group(1) if cpu else "?", gpu.group(1) if gpu else "?",
            spl.group(1) if spl else "?", statistics.median(v))


print(f"{'ctx':>6s} {'CPU_MB':>8s} {'GPU_MB':>9s} {'splits':>7s} {'tok/s':>7s}", flush=True)
for ctx in (8192, 4096, 2048, 1024):
    r = run(ctx)
    if r:
        print(f"{ctx:>6d} {r[0]:>8s} {r[1]:>9s} {r[2]:>7s} {r[3]:>7.1f}", flush=True)
    else:
        print(f"{ctx:>6d} FAILED", flush=True)
print("CTX_DONE")
