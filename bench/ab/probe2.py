import subprocess, time, json, urllib.request, os, random, string, statistics

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat")

subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)
log = open("/content/bench.log", "w")
p = subprocess.Popen(
    [BIN, "-m", MODEL, "-ngl", "99", "-c", "8192", "--jinja", "--alias", "c",
     "--host", "127.0.0.1", "--port", "8890", "--no-warmup",
     "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024", "-t", "2"],
    stdout=log, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
for _ in range(90):
    time.sleep(2)
    try:
        urllib.request.urlopen("http://127.0.0.1:8890/health", timeout=2)
        break
    except Exception:
        pass


def call(n_words, npred, cache=True):
    words = ["".join(random.choices(string.ascii_lowercase, k=6)) for _ in range(n_words)]
    prompt = " ".join(words)
    body = json.dumps({"prompt": prompt, "n_predict": npred, "temperature": 0,
                       "cache_prompt": cache, "stream": False}).encode()
    r = urllib.request.Request("http://127.0.0.1:8890/completion", data=body,
                               headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=300).read())
    t = d.get("timings", {})
    return t.get("prompt_n", 0), t.get("prompt_ms", 0), t.get("predicted_n", 0), t.get("predicted_ms", 0)


print("warmup...")
for _ in range(6):
    call(16, 8)

print("\nntok   prompt_ms(median of 3)")
rows = []
for w in (16, 32, 64, 128, 256):
    vals, n = [], 0
    for _ in range(3):
        a, b, c, d = call(w, 1)
        n = a
        vals.append(b)
    med = statistics.median(vals)
    rows.append((n, med))
    print(f"{n:4d}   {med:8.0f}   ({', '.join(f'{v:.0f}' for v in vals)})")

xs = [r[0] for r in rows]
ys = [r[1] for r in rows]
mx, my = statistics.mean(xs), statistics.mean(ys)
slope = sum((x - mx) * (y - my) for x, y in rows) / sum((x - mx) ** 2 for x in xs)
inter = my - slope * mx
print(f"\nfit: {inter:.0f} ms + {slope:.2f} ms/token")

vals = []
for _ in range(3):
    a, b, c, d = call(16, 32)
    vals.append(c / max(d, 1) * 1000)
dec = statistics.median(vals)
step = 1000 / dec
print(f"decode: {dec:.1f} tok/s  ({step:.1f} ms/step)")
print(f"32-token forward = {inter + slope*32:.0f} ms  ->  R = {(inter + slope*32)/step:.2f}")
print("PROBE2_DONE")
p.kill()
