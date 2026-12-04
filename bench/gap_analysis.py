import subprocess, time, json, urllib.request, os, signal, csv, io, statistics

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat")

subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

p = subprocess.Popen(
    ["nsys", "profile", "-o", "/content/prof2", "--force-overwrite", "true",
     "--trace=cuda", "--sample=none", "--cpuctxsw=none",
     BIN, "-m", MODEL, "-ngl", "99", "-c", "4096", "--jinja", "--alias", "c",
     "--host", "127.0.0.1", "--port", "8895", "--no-warmup",
     "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "2"],
    stdout=open("/content/nsys2.log", "w"), stderr=subprocess.STDOUT,
    env=ENV, start_new_session=True)

ok = False
for _ in range(150):
    time.sleep(2)
    try:
        urllib.request.urlopen("http://127.0.0.1:8895/health", timeout=2)
        ok = True
        break
    except Exception:
        pass
print("health:", ok, flush=True)


def gen(n):
    body = json.dumps({"prompt": "the quick brown fox jumps over the lazy dog while models learn patterns and generalize",
                       "n_predict": n, "temperature": 0, "cache_prompt": False, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8895/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=900).read())
    t = d.get("timings", {})
    return t.get("predicted_n", 0), t.get("predicted_ms", 0)


if ok:
    gen(8)
    n, ms = gen(48)
    print(f"gen {n} tok / {ms:.0f} ms -> {n/max(ms,1)*1000:.1f} t/s", flush=True)

time.sleep(3)
try:
    os.kill(p.pid, signal.SIGINT)
except Exception:
    pass
time.sleep(12)
subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)

subprocess.run("nsys stats --report cuda_gpu_trace --format csv --force-export=true "
               "/content/prof2.nsys-rep > /content/trace.csv 2>/dev/null", shell=True)

rows, hdr = [], None
for line in open("/content/trace.csv", errors="replace").read().splitlines():
    if not line.strip():
        continue
    try:
        r = next(csv.reader(io.StringIO(line)))
    except Exception:
        continue
    if hdr is None and any("Start" in c for c in r):
        hdr = r
        continue
    if hdr and len(r) == len(hdr):
        rows.append(dict(zip(hdr, r)))
print("trace rows:", len(rows), flush=True)
if rows:
    scol = next(h for h in hdr if h.strip().startswith("Start"))
    dcol = next(h for h in hdr if h.strip().startswith("Duration"))
    ncol = next(h for h in hdr if h.strip() == "Name")
    ev = []
    for r in rows:
        try:
            ev.append((float(r[scol]), float(r[dcol]), r[ncol]))
        except Exception:
            pass
    ev.sort()
    # 只看最后 2500ms（解码窗口）
    t_end = ev[-1][0] + ev[-1][1]
    win_start = t_end - 2500e6
    w = [e for e in ev if e[0] >= win_start]
    busy = sum(e[1] for e in w)
    span = (w[-1][0] + w[-1][1]) - w[0][0]
    gaps = [w[i+1][0] - (w[i][0] + w[i][1]) for i in range(len(w) - 1)]
    gaps_pos = [g for g in gaps if g > 0]
    print(f"\nwindow: {span/1e6:.0f} ms, kernels={len(w)}, busy={busy/1e6:.0f} ms "
          f"({busy/span*100:.0f}%), idle={(span-busy)/1e6:.0f} ms", flush=True)
    if gaps_pos:
        gaps_pos.sort()
        print(f"gaps: n={len(gaps_pos)} total={sum(gaps_pos)/1e6:.0f}ms "
              f"median={statistics.median(gaps_pos)/1000:.1f}us "
              f"p90={gaps_pos[int(len(gaps_pos)*0.9)]/1000:.1f}us "
              f"p99={gaps_pos[int(len(gaps_pos)*0.99)]/1000:.1f}us "
              f"max={gaps_pos[-1]/1000:.1f}us", flush=True)
    # 空隙最大的前 8 个，看看前后是什么 kernel
    pairs = sorted(((g, w[i][2], w[i+1][2]) for i, g in enumerate(gaps) if g > 0), reverse=True)[:8]
    print("\n最大空隙（us）与前后的 kernel:", flush=True)
    for g, a, b in pairs:
        print(f"  {g/1000:8.1f}  {a[:34]:34s} -> {b[:34]}", flush=True)
print("GAP_DONE")
