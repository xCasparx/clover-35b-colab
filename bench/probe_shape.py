import subprocess, os, time, json, urllib.request, statistics

BIN = "/content/lcpp/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
LD = "/content/lcpp/build/bin:/usr/local/cuda-13.0/compat"
PORT = 8893

subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)
env = dict(os.environ, LD_LIBRARY_PATH=LD)
p = subprocess.Popen(
    [BIN, "-m", MODEL, "-ngl", "99", "-c", "8192", "--jinja", "--alias", "c",
     "--host", "127.0.0.1", "--port", str(PORT), "--no-warmup",
     "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256", "-t", "2"],
    stdout=open("/content/bench.log", "w"), stderr=subprocess.STDOUT,
    env=env, start_new_session=True)
for _ in range(90):
    time.sleep(2)
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
        break
    except Exception:
        pass

# 固定 prompt，固定 token 数，关掉 cache_prompt → 每次都是相同形状
PROMPT = ("the quick brown fox jumps over the lazy dog while machine learning models "
          "learn patterns from data and generalize to new examples in many ways today")


def call(cache=False, npred=1):
    body = json.dumps({"prompt": PROMPT, "n_predict": npred, "temperature": 0,
                       "cache_prompt": cache, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=300).read())
    t = d.get("timings", {})
    return t.get("prompt_n", 0), t.get("prompt_ms", 0), t.get("predicted_n", 0), t.get("predicted_ms", 0)


print("同形状重复 10 次（cache_prompt=false）:", flush=True)
vals = []
for i in range(10):
    n, ms, _, _ = call(False)
    vals.append(ms)
    print(f"  run{i}: n={n} ms={ms:.0f}", flush=True)

print(f"\n前3次中位={statistics.median(vals[:3]):.0f}ms  后5次中位={statistics.median(vals[5:]):.0f}ms", flush=True)

print("\n解码（同形状）:", flush=True)
d = []
for i in range(3):
    n, ms, pn, pms = call(False, 32)
    d.append(pn / max(pms, 1) * 1000)
    print(f"  run{i}: {pn} tok in {pms:.0f}ms -> {d[-1]:.1f} t/s", flush=True)
p.kill()
print("SHAPE_DONE")
