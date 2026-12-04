import subprocess, time, json, urllib.request, os, random, string

SRC = "/content/cs2"
BIN = SRC + "/build/bin/llama-server"
MODEL = "/content/models/clover.gguf"
ENV = dict(os.environ, LD_LIBRARY_PATH=SRC + "/build/bin:/usr/local/cuda-13.0/compat")

subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
time.sleep(3)
log = open("/content/bench.log", "w")
p = subprocess.Popen(
    [BIN, "-m", MODEL, "-ngl", "99", "-c", "4096", "--jinja", "--alias", "c",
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


def call(prompt, npred, cache):
    body = json.dumps({"prompt": prompt, "n_predict": npred, "temperature": 0,
                       "cache_prompt": cache, "stream": False}).encode()
    r = urllib.request.Request("http://127.0.0.1:8890/completion", data=body,
                               headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return d.get("timings", {})


def fresh(n_tok=32):
    # 每次换一段不同的文本，保证缓存一定 miss
    words = ["".join(random.choices(string.ascii_lowercase, k=6)) for _ in range(n_tok)]
    return " ".join(words)


print("=== 预热 ===")
call(fresh(), 4, False)

print("\n=== A: cache_prompt=false（我之前的测法）===")
for i in range(3):
    t = call(fresh(), 1, False)
    print(f"  run{i}: n={t.get('prompt_n')} ms={t.get('prompt_ms',0):.0f}")

print("\n=== B: cache_prompt=true（全新 prompt，无缓存命中）===")
for i in range(3):
    t = call(fresh(), 1, True)
    print(f"  run{i}: n={t.get('prompt_n')} ms={t.get('prompt_ms',0):.0f}")

print("\n=== C: 同一 prompt 连发两次（第二次应命中缓存）===")
pr = fresh()
t1 = call(pr, 1, True)
t2 = call(pr, 1, True)
print(f"  first : n={t1.get('prompt_n')} ms={t1.get('prompt_ms',0):.0f}")
print(f"  second: n={t2.get('prompt_n')} ms={t2.get('prompt_ms',0):.0f}")

print("\n=== D: 单步解码（AR）===")
t = call(fresh(), 16, False)
print(f"  pred_n={t.get('predicted_n')} ms={t.get('predicted_ms',0):.0f} -> {t.get('predicted_n',0)/max(t.get('predicted_ms',1),1)*1000:.1f} tok/s")
print("PROBE_DONE")
p.kill()
