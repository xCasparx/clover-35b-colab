import subprocess, time, json, urllib.request, os, statistics
B = "/content/cs2/build/bin"
D = "/content/models/qwen3-0.6b.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=f"{B}:/usr/local/cuda-13.0/compat")


def run(extra, label, port=8888):
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(4)
    p = subprocess.Popen([f"{B}/llama-server", "-m", "/content/models/clover.gguf", "-ngl", "99",
                          "-c", "4096", "--jinja", "--alias", "c", "--host", "127.0.0.1",
                          "--port", str(port), "--no-warmup", "-fa", "on", "-ctk", "q8_0",
                          "-ctv", "q8_0", "-t", "2"] + extra,
                         stdout=open(f"/content/s_{label}.log", "w"), stderr=subprocess.STDOUT,
                         env=ENV, start_new_session=True)
    ok = False
    for _ in range(150):
        time.sleep(2)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            ok = True
            break
        except Exception:
            pass
    if not ok:
        print(f"{label:22s} FAILED {open(f'/content/s_{label}.log', errors='replace').read()[-260:]}", flush=True)
        return

    def gen(n=128):
        body = json.dumps({"prompt": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
                           "n_predict": n, "temperature": 0, "cache_prompt": False, "stream": False}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                     headers={"Content-Type": "application/json"})
        d = json.loads(urllib.request.urlopen(req, timeout=900).read())
        t = d.get("timings", {})
        return t.get("predicted_n", 0) / max(t.get("predicted_ms", 1), 1) * 1000, d.get("content", "")
    gen(16)
    v = [gen() for _ in range(2)]
    med = statistics.median([x[0] for x in v])
    print(f"{label:22s} {med:6.2f} tok/s   {v[0][1][:70]!r}", flush=True)
    p.kill()


run([], "baseline")
run(["-md", D, "-ngld", "99", "--spec-draft-n-max", "8", "--spec-draft-n-min", "4"], "spec 8")
run(["-md", D, "-ngld", "99", "--spec-draft-n-max", "16", "--spec-draft-n-min", "4"], "spec 16")
print("SPEC_DONE")
