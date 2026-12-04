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
     "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "64", "-t", "2"],
    stdout=log, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
for _ in range(90):
    time.sleep(2)
    try:
        urllib.request.urlopen("http://127.0.0.1:8890/health", timeout=2)
        break
    except Exception:
        pass


def call(n_words, npred=1, cache=True):
    words = ["".join(random.choices(string.ascii_lowercase, k=6)) for _ in range(n_words)]
    body = json.dumps({"prompt": " ".join(words), "n_predict": npred, "temperature": 0,
                       "cache_prompt": cache, "stream": False}).encode()
    r = urllib.request.Request("http://127.0.0.1:8890/completion", data=body,
                               headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=300).read())
    t = d.get("timings", {})
    return t.get("prompt_n", 0), t.get("prompt_ms", 0)


for _ in range(6):
    call(16, 8)

print("ntok   ms (3 runs)")
for w in (1, 2, 4, 8, 16):
    vals, n = [], 0
    for _ in range(3):
        a, b = call(w)
        n = a
        vals.append(b)
    print(f"{n:4d}   {statistics.median(vals):6.0f}   ({', '.join(f'{v:.0f}' for v in vals)})", flush=True)

print("\n--- 连续两次同一 prompt（第二次命中缓存）---")
words = ["".join(random.choices(string.ascii_lowercase, k=6)) for _ in range(16)]
pr = " ".join(words)
for i in range(2):
    body = json.dumps({"prompt": pr, "n_predict": 1, "temperature": 0,
                       "cache_prompt": True, "stream": False}).encode()
    r = urllib.request.Request("http://127.0.0.1:8890/completion", data=body,
                               headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=300).read())
    t = d.get("timings", {})
    print(f"  call{i}: n={t.get('prompt_n')} ms={t.get('prompt_ms',0):.0f}")
print("PROBE4_DONE")
p.kill()
