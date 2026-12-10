"""端到端：重编 bd（带 --stream）→ 起服务 → 测三个 API。"""
import json, os, re, subprocess, sys, time, urllib.request

REPO = "/content/clover"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"

# 1) 重编 bd
print("[1] 重编 bd…", flush=True)
r = subprocess.run(
    ["g++", "-O3", "-march=native", "-std=c++17", f"{REPO}/app/bd.cpp",
     "-I/tmp/src/ggml/include", "-I/tmp/src/include",
     "-L/content/cs2/build/bin", "-lllama", "-lggml", "-lggml-base", "-lggml-cpu",
     "-Wl,-rpath,/content/cs2/build/bin", "-o", "/content/bd"],
    capture_output=True, text=True)
print("   rc =", r.returncode, r.stderr[-300:] if r.returncode else "OK", flush=True)
if r.returncode:
    sys.exit(1)

# 2) 起服务
print("[2] 起服务…", flush=True)
subprocess.run("pkill -f 'app/bd_server.py' ; pkill -x bd ; pkill -x llama-server",
               shell=True, capture_output=True)
time.sleep(1)
slog = open("/content/server.log", "wb")
subprocess.Popen([sys.executable, f"{REPO}/app/bd_server.py"], env=env,
                 stdout=slog, stderr=subprocess.STDOUT, start_new_session=True)
for i in range(40):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8889/api/health", timeout=1) as h:
            print("   health:", h.read().decode()[:160], flush=True)
            break
    except Exception:
        time.sleep(1)
else:
    print("   服务没起来，看 /content/server.log", flush=True)
    sys.exit(1)

# 3) 测静态页
print("[3] 静态页…", flush=True)
with urllib.request.urlopen("http://127.0.0.1:8889/", timeout=5) as h:
    html = h.read().decode()
print("   index.html", len(html), "字节 |", "modeSel" in html and "✓ 模式选择器在" or "✗ 缺模式选择器", flush=True)

# 4) 切到 bd3 并测流式
print("[4] 切 bd3（首次约 60s）…", flush=True)
req = urllib.request.Request("http://127.0.0.1:8889/api/mode",
                             data=json.dumps({"mode": "bd3"}).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=200) as h:
    print("   mode:", h.read().decode()[:120], flush=True)

print("[5] 流式请求…", flush=True)
req = urllib.request.Request("http://127.0.0.1:8889/api/diffuse",
                             data=json.dumps({"prompt": "用三句话解释什么是数据库索引", "steps": 200}).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
chunks, text, done = 0, "", None
with urllib.request.urlopen(req, timeout=600) as h:
    buf = b""
    while True:
        b = h.read(256)
        if not b:
            break
        buf += b
        while b"\n\n" in buf:
            part, buf = buf.split(b"\n\n", 1)
            line = part.decode(errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            pl = line[5:].strip()
            if not pl or pl == "[DONE]":
                continue
            j = json.loads(pl)
            if "delta" in j:
                chunks += 1
                text += j["delta"]
                if chunks <= 3:
                    print(f"   #{chunks} +{len(j['delta'])}字 @ {time.time()-t0:.1f}s", flush=True)
            elif j.get("done"):
                done = j
            elif "error" in j:
                print("   error:", j, flush=True)
print(f"\n   收到 {chunks} 个增量块，{len(text)} 字，总耗时 {time.time()-t0:.1f}s", flush=True)
print("   done:", done, flush=True)
print("   文本尾部:", text.strip()[-90:], flush=True)
print("\nE2E_DONE", flush=True)
