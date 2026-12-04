import subprocess, time, json, urllib.request, os, csv, io, re

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat")

METRICS = ",".join([
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
])

subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

p = subprocess.Popen(
    ["ncu", "--target-processes", "all", "--csv", "--metrics", METRICS,
     "--launch-count", "2", "--kernel-name-base", "function",
     BIN, "-m", MODEL, "-ngl", "99", "-c", "4096", "--jinja", "--alias", "c",
     "--host", "127.0.0.1", "--port", "8897", "--no-warmup",
     "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "2"],
    stdout=open("/content/ncu2.log", "w"), stderr=subprocess.STDOUT,
    env=ENV, start_new_session=True)

ok = False
for _ in range(180):
    time.sleep(2)
    try:
        urllib.request.urlopen("http://127.0.0.1:8897/health", timeout=2)
        ok = True
        break
    except Exception:
        pass
print("health:", ok, flush=True)

if ok:
    body = json.dumps({"prompt": "the quick brown fox jumps over the lazy dog while models learn patterns",
                       "n_predict": 16, "temperature": 0, "cache_prompt": False, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8897/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=1200).read())
        t = d.get("timings", {})
        print(f"gen {t.get('predicted_n')} tok / {t.get('predicted_ms',0):.0f}ms", flush=True)
    except Exception as e:
        print("gen err", e, flush=True)

time.sleep(5)
subprocess.run(["pkill", "-f", "ncu"], capture_output=True)
subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

raw = open("/content/ncu2.log", errors="replace").read()
rows = []
for line in raw.splitlines():
    if line.startswith('"ID"') or re.match(r'^"\d+","', line):
        try:
            rows.append(next(csv.reader(io.StringIO(line))))
        except Exception:
            pass
print("csv rows:", len(rows), flush=True)
if rows:
    hdr = rows[0]
    print("cols:", hdr[:4], "...", len(hdr), flush=True)
    # 每行: ID, Process Name, Process ID, Thread ID, Device, Context, Stream, Kernel Name, ...
    for r in rows[1:]:
        if len(r) < 10:
            continue
        name = r[7] if len(r) > 7 else "?"
        vals = r[-11:] if len(r) >= 11 else r
        print(f"--- {name[:60]}", flush=True)
        print("   ", " | ".join(str(v) for v in vals), flush=True)
else:
    print(raw[-2000:], flush=True)
print("P0_DONE")
