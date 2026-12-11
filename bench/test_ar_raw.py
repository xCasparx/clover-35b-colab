"""直接看 /api/chat 的原始 SSE 前几行，确认 AR 是否真的坏了。"""
import json, urllib.request

rq = urllib.request.Request("http://127.0.0.1:8889/api/mode",
                            data=json.dumps({"mode": "ar"}).encode(),
                            headers={"Content-Type": "application/json"})
with urllib.request.urlopen(rq, timeout=300) as h:
    print("mode:", h.read().decode()[:100], flush=True)

rq = urllib.request.Request("http://127.0.0.1:8889/api/chat",
                            data=json.dumps({"messages": [{"role": "user", "content": "说三个字"}],
                                             "max_tokens": 32}).encode(),
                            headers={"Content-Type": "application/json"})
n = 0
with urllib.request.urlopen(rq, timeout=300) as h:
    for _ in range(400):
        raw = h.readline()
        if not raw:
            break
        line = raw.decode(errors="ignore").rstrip()
        if not line:
            continue
        print("RAW:", line[:160], flush=True)
        n += 1
        if n >= 12:
            break
print("AR_RAW_DONE", flush=True)
