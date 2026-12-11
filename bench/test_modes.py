"""三档模式全测：ar / bd2 / bd3，各发一个短请求。"""
import json, subprocess, sys, time, urllib.request

BASE = "http://127.0.0.1:8889"
Q = "用一句话解释什么是索引"


def post(path, obj, timeout=600):
    rq = urllib.request.Request(BASE + path, data=json.dumps(obj).encode(),
                                headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(rq, timeout=timeout)


def stream(path, obj, label):
    t0 = time.time()
    chunks, text, done = 0, "", None
    with post(path, obj) as h:
        while True:
            raw = h.readline()
            if not raw:
                break
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            pl = line[5:].strip()
            if not pl or pl == "[DONE]":
                continue
            j = json.loads(pl)
            # BD 走自定义格式 {"delta": "..."}；AR 转发的是 OpenAI 格式
            # {"choices":[{"delta":{"content"/"reasoning_content": "..."}}]}
            d = j.get("delta")
            if d is None:
                d = (j.get("choices") or [{}])[0].get("delta") or {}
            if isinstance(d, str):
                chunks += 1
                text += d
            elif isinstance(d, dict) and (d.get("content") or d.get("reasoning_content")):
                chunks += 1
                text += d.get("content") or d.get("reasoning_content") or ""
            if j.get("done"):
                done = j
                break
            if "error" in j:
                print(f"   {label} error: {j}", flush=True)
                return False
    el = time.time() - t0
    ok = len(text.strip()) > 10
    print(f"   {label}: {chunks} 块 / {len(text)} 字 / {el:.1f}s | "
          f"{'✓' if ok else '✗'} | {text.strip()[:70]!r}", flush=True)
    return ok


for mode in ("bd2", "ar", "bd3"):
    print(f"\n===== {mode} =====", flush=True)
    try:
        with post("/api/mode", {"mode": mode}, timeout=300) as h:
            j = json.loads(h.read())
        print("   切换:", j.get("ok"), j.get("label"), flush=True)
        if not j.get("ok"):
            continue
        path = "/api/chat" if mode == "ar" else "/api/diffuse"
        body = {"messages": [{"role": "user", "content": Q}]} if mode == "ar" else {"prompt": Q}
        stream(path, body, mode)
    except Exception as e:
        print(f"   {mode} 失败: {e}", flush=True)

print("\nMODES_DONE", flush=True)
