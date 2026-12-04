import subprocess, time, json, urllib.request, os, signal

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat")

subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

p = subprocess.Popen(
    ["nsys", "profile", "-o", "/content/prof", "--force-overwrite", "true",
     "--trace=cuda", "--sample=none", "--cpuctxsw=none",
     BIN, "-m", MODEL, "-ngl", "99", "-c", "4096", "--jinja", "--alias", "c",
     "--host", "127.0.0.1", "--port", "8899", "--no-warmup",
     "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "2"],
    stdout=open("/content/nsys.log", "w"), stderr=subprocess.STDOUT,
    env=ENV, start_new_session=True)

ok = False
for _ in range(120):
    time.sleep(2)
    try:
        urllib.request.urlopen("http://127.0.0.1:8899/health", timeout=2)
        ok = True
        break
    except Exception:
        pass
print("health:", ok, flush=True)


def gen(n):
    body = json.dumps({"prompt": "the quick brown fox jumps over the lazy dog while machine learning models learn",
                       "n_predict": n, "temperature": 0, "cache_prompt": False, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8899/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    t = d.get("timings", {})
    return t.get("predicted_n", 0), t.get("predicted_ms", 0)


if ok:
    gen(8)
    n, ms = gen(64)
    print(f"gen: {n} tok / {ms:.0f} ms -> {n/max(ms,1)*1000:.1f} t/s", flush=True)

time.sleep(3)
try:
    os.kill(p.pid, signal.SIGINT)
except Exception as e:
    print("sigint err", e, flush=True)
time.sleep(15)
subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

r = subprocess.run("ls -lh /content/prof.nsys-rep 2>&1", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
r = subprocess.run("nsys stats --report cuda_gpu_kern_sum --format table /content/prof.nsys-rep 2>&1 | head -32",
                   shell=True, capture_output=True, text=True)
print(r.stdout[:3000], flush=True)
print("NSYS_DONE")
