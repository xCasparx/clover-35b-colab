import subprocess, time, json, urllib.request, os, signal

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat")

subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

p = subprocess.Popen(
    ["ncu", "--target-processes", "all", "--kernel-name", "regex:mul_mat_vec_q",
     "--launch-count", "12", "--metrics",
     "gpu__time_duration.sum,dram__bytes_read.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,"
     "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,"
     "launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active",
     BIN, "-m", MODEL, "-ngl", "99", "-c", "4096", "--jinja", "--alias", "c",
     "--host", "127.0.0.1", "--port", "8898", "--no-warmup",
     "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "2"],
    stdout=open("/content/ncu.log", "w"), stderr=subprocess.STDOUT,
    env=ENV, start_new_session=True)

ok = False
for _ in range(150):
    time.sleep(2)
    try:
        urllib.request.urlopen("http://127.0.0.1:8898/health", timeout=2)
        ok = True
        break
    except Exception:
        pass
print("health:", ok, flush=True)

if ok:
    body = json.dumps({"prompt": "the quick brown fox jumps over the lazy dog while models learn",
                       "n_predict": 24, "temperature": 0, "cache_prompt": False, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8898/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=900).read())
        tm = d.get("timings", {})
        print(f"gen {tm.get('predicted_n')} tok in {tm.get('predicted_ms',0):.0f}ms (wall {time.time()-t0:.0f}s, ncu overhead)", flush=True)
    except Exception as e:
        print("gen err", e, flush=True)

time.sleep(5)
subprocess.run(["pkill", "-f", "ncu"], capture_output=True)
subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

log = open("/content/ncu.log", errors="replace").read()
# 只打印含指标的段落
import re
blocks = re.findall(r"(mul_mat_vec_q.*?\n(?:.*\n){0,20})", log)
print("=== ncu sections ===", flush=True)
for b in blocks[:3]:
    print(b[:900], flush=True)
if not blocks:
    print(log[-2500:], flush=True)
print("NCU_DONE")
