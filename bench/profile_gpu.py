import subprocess, time, json, urllib.request, threading

SAMPLES = []
STOP = False


def sampler():
    while not STOP:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.sm",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        try:
            g, m, p, c = [x.strip() for x in r.stdout.strip().split(",")]
            SAMPLES.append((float(g), float(m), float(p), float(c)))
        except Exception:
            pass
        time.sleep(0.5)


def gen(npred):
    body = json.dumps({"prompt": "the quick brown fox jumps over the lazy dog while machine learning models learn",
                       "n_predict": npred, "temperature": 0, "cache_prompt": False, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8888/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    wall = time.time() - t0
    t = d.get("timings", {})
    return t.get("predicted_n", 0), t.get("predicted_ms", 0), wall


# 预热
gen(8)
gen(8)

th = threading.Thread(target=sampler, daemon=True)
th.start()
n, ms, wall = gen(128)
STOP = True
time.sleep(1)

if SAMPLES:
    g = [s[0] for s in SAMPLES]
    m = [s[1] for s in SAMPLES]
    p = [s[2] for s in SAMPLES]
    c = [s[3] for s in SAMPLES]
    print(f"decode: {n} tok in {ms:.0f}ms -> {n/max(ms,1)*1000:.1f} tok/s", flush=True)
    print(f"GPU util  : avg {sum(g)/len(g):5.1f}%  max {max(g):5.1f}%", flush=True)
    print(f"MEM util  : avg {sum(m)/len(m):5.1f}%  max {max(m):5.1f}%", flush=True)
    print(f"power     : avg {sum(p)/len(p):5.1f} W", flush=True)
    print(f"SM clock  : avg {sum(c)/len(c):5.0f} MHz", flush=True)
    print(f"samples   : {len(SAMPLES)}", flush=True)
else:
    print("no samples", flush=True)
print("PROFILE_DONE")
