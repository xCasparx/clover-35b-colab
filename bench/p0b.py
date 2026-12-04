import subprocess, time, json, urllib.request, os, csv, io, re, collections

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
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
])

subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

p = subprocess.Popen(
    ["ncu", "--target-processes", "all", "--csv", "--metrics", METRICS,
     "--kernel-name", "regex:mul_mat_vec_q", "--launch-count", "10",
     BIN, "-m", MODEL, "-ngl", "99", "-c", "4096", "--jinja", "--alias", "c",
     "--host", "127.0.0.1", "--port", "8896", "--no-warmup",
     "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "2"],
    stdout=open("/content/ncu3.log", "w"), stderr=subprocess.STDOUT,
    env=ENV, start_new_session=True)

ok = False
for _ in range(180):
    time.sleep(2)
    try:
        urllib.request.urlopen("http://127.0.0.1:8896/health", timeout=2)
        ok = True
        break
    except Exception:
        pass
print("health:", ok, flush=True)

if ok:
    body = json.dumps({"prompt": "the quick brown fox jumps over the lazy dog while models learn patterns",
                       "n_predict": 20, "temperature": 0, "cache_prompt": False, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8896/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
        t = d.get("timings", {})
        print(f"gen {t.get('predicted_n')} tok / {t.get('predicted_ms',0):.0f}ms", flush=True)
    except Exception as e:
        print("gen err", e, flush=True)

time.sleep(6)
subprocess.run(["pkill", "-f", "ncu"], capture_output=True)
subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

raw = open("/content/ncu3.log", errors="replace").read()
rows, hdr = [], None
for line in raw.splitlines():
    if not line.startswith('"'):
        continue
    try:
        r = next(csv.reader(io.StringIO(line)))
    except Exception:
        continue
    if r and r[0] == "ID":
        hdr = r
    elif hdr and len(r) == len(hdr):
        rows.append(dict(zip(hdr, r)))

print("rows:", len(rows), flush=True)
if not rows:
    print(raw[-1500:], flush=True)
else:
    kcol = next(h for h in hdr if "Kernel Name" in h)
    mcol = next(h for h in hdr if h.strip() == "Metric Name")
    vcol = next(h for h in hdr if h.strip() == "Metric Value")
    icol = next(h for h in hdr if h.strip() == "ID")
    S = {
        "gpu__time_duration.sum": "dur_us", "dram__bytes_read.sum": "dram_MB",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram%",
        "lts__t_sector_hit_rate.pct": "L2hit%",
        "lts__throughput.avg.pct_of_peak_sustained_elapsed": "L2%",
        "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio": "sec/req",
        "sm__warps_active.avg.pct_of_peak_sustained_active": "occ%",
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio": "lgSB",
        "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio": "lgThr",
    }
    agg = collections.OrderedDict()
    for r in rows:
        agg.setdefault(r.get(icol), {})[S.get(r.get(mcol), "")] = r.get(vcol, "")
    print(f"{'#':>3s} {'dur_us':>8s} {'dram_MB':>8s} {'dram%':>6s} {'L2hit%':>7s} {'L2%':>6s} {'sec/req':>7s} {'occ%':>6s} {'lgSB':>6s} {'lgThr':>6s}", flush=True)
    for i, m in agg.items():
        def g(n, d=1.0):
            try:
                return f"{float(m.get(n, ''))/d:.1f}"
            except Exception:
                return "-"
        print(f"{i:>3s} {g('dur_us',1000):>8s} {g('dram_MB',1e6):>8s} {g('dram%'):>6s} "
              f"{g('L2hit%'):>7s} {g('L2%'):>6s} {g('sec/req'):>7s} {g('occ%'):>6s} "
              f"{g('lgSB'):>6s} {g('lgThr'):>6s}", flush=True)
print("P0B_DONE")
