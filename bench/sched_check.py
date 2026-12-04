import subprocess, time, json, urllib.request, os, re, collections

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat",
           GGML_SCHED_DEBUG="2")

subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

p = subprocess.Popen(
    [BIN, "-m", MODEL, "-ngl", "99", "-c", "4096", "--jinja", "--alias", "c",
     "--host", "127.0.0.1", "--port", "8894", "--no-warmup",
     "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "2", "-lv", "4"],
    stdout=open("/content/sched.log", "w"), stderr=subprocess.STDOUT,
    env=ENV, start_new_session=True)

ok = False
for _ in range(150):
    time.sleep(2)
    try:
        urllib.request.urlopen("http://127.0.0.1:8894/health", timeout=2)
        ok = True
        break
    except Exception:
        pass
print("health:", ok, flush=True)

if ok:
    body = json.dumps({"prompt": "the quick brown fox jumps over the lazy dog",
                       "n_predict": 6, "temperature": 0, "cache_prompt": False, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8894/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=900).read())
    t = d.get("timings", {})
    print(f"gen {t.get('predicted_n')} tok / {t.get('predicted_ms',0):.0f}ms", flush=True)

time.sleep(2)
subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(2)

log = open("/content/sched.log", errors="replace").read()
print("log size:", len(log), flush=True)

# graph splits
sp = re.findall(r"graph splits\s*=\s*(\d+)", log)
print("graph splits 记录数:", len(sp), flush=True)
if sp:
    print("  分布:", collections.Counter(sp).most_common(6), flush=True)

# 分段数 / 后端切换
for pat in [r"splits = (\d+)", r"n_splits[= ](\d+)", r"nodes = (\d+)",
            r"split #(\d+)", r"graph_compute:.*?(\d+) nodes"]:
    m = re.findall(pat, log)
    if m:
        print(f"  {pat}: n={len(m)} 分布={collections.Counter(m).most_common(4)}", flush=True)

# 采样几条典型日志
lines = [l for l in log.splitlines() if "split" in l.lower()][:6]
print("\n样例:", flush=True)
for l in lines:
    print("  ", l[:150], flush=True)
print("SCHED_DONE")
