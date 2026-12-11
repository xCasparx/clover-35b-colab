#!/usr/bin/env python3
"""Clover on Colab —— 一体化服务。

一个端口同时提供：
  · 静态网页（app/web/）
  · POST /api/mode     {"mode":"ar"|"bd2"|"bd3"}   切换后端（约 60s，模型要重新加载）
  · POST /api/chat      AR 流式（SSE，转发 llama-server）
  · POST /api/diffuse   BD 流式（SSE，转发 bd --serve --stream）
  · GET  /api/health

T4 只有 15GB，模型 13.74GB —— AR 与 BD 不能同时驻留，所以按需切换。
"""
import json
import os
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")

MODEL = os.environ.get("CLOVER_MODEL", "/content/models/clover.gguf")
CTX = os.environ.get("CLOVER_CTX", "2048")          # MiniPlus 13.74GiB，4096 会 OOM
BD_BIN = os.environ.get("CLOVER_BD", "/content/bd")
AR_BIN = "/content/cs2/build/bin/llama-server"
LIBPATH = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
PORT = int(os.environ.get("CLOVER_PORT", "8889"))
AR_PORT = 8888

# 模式 -> bd 的块大小。b2 最保守（每步约 1 个 token），b3 是速度/质量拐点。
MODES = {
    # 实测（4 个提示词 × 1024 token，字符级周期性检测）：
    #   b2 → 4/4 正常，最长写到 2048 token / 1206 词仍干净
    #   b3 → 2/4 正常（技术解释、故事两个长文提示退化成 plain/ara 循环）
    "bd2": {"block": 2, "label": "BD · 稳定 / 长文（b2）"},
    "bd3": {"block": 3, "label": "BD · 快速（b3，长文可能退化）"},
    "ar":  {"block": 0, "label": "AR · 自回归"},
}

ENV = dict(os.environ)
ENV["LD_LIBRARY_PATH"] = LIBPATH

LOCK = threading.Lock()
STATE = {"mode": None, "bd": None, "ar": False}


def _pids(name):
    r = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.strip()]


def stop_all():
    for p in ("llama-server", "bd"):
        subprocess.run(["pkill", "-x", p], capture_output=True)
    for _ in range(30):
        if not _pids("llama-server") and not _pids("bd"):
            return
        time.sleep(0.5)


def start_bd(block):
    stop_all()
    STATE["ar"] = False
    cmd = [BD_BIN, "-m", MODEL, "-ngl", "99", "-c", CTX,
           "--snapshot", "--block", str(block), "--serve", "--stream"]
    p = subprocess.Popen(cmd, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open("/content/bd.log", "wb"), start_new_session=True,
                         text=True, bufsize=1)
    # 模型加载约 40~60s：轮询 stderr 日志里的加载完成标志
    for _ in range(150):
        if p.poll() is not None:
            return False
        try:
            with open("/content/bd.log", "rb") as f:
                tail = f.read()[-4000:]
            if b"n_devices: using device" in tail and b"llama_model_load" in tail:
                break
        except Exception:
            pass
        time.sleep(1)
    STATE["bd"] = p
    return p.poll() is None


def start_ar():
    stop_all()
    STATE["bd"] = None
    cmd = [AR_BIN, "-m", MODEL, "-ngl", "99", "-c", "4096", "-fa", "on", "--jinja",
           "--alias", "Clover-35B-A3B", "--host", "127.0.0.1", "--port", str(AR_PORT),
           "-t", "2", "--no-warmup"]
    subprocess.Popen(cmd, env=ENV, stdout=open("/content/ar.log", "wb"),
                     stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(150):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{AR_PORT}/health", timeout=1) as r:
                if r.status == 200:
                    STATE["ar"] = True
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def switch(mode):
    # 默认 bd2：它是唯一 4/4 可靠的档位（b3 长文会退化）
    mode = (mode or "bd2").lower()
    if mode not in MODES:
        mode = "bd2"
    if STATE["mode"] == mode and (
            (mode == "ar" and STATE["ar"]) or
            (mode != "ar" and STATE["bd"] and STATE["bd"].poll() is None)):
        return True, mode
    ok = start_ar() if mode == "ar" else start_bd(MODES[mode]["block"])
    if ok:
        STATE["mode"] = mode
    return ok, mode


# ── 路由 ────────────────────────────────────────────────────────────────────

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode())

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def _sse_head(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        # 关键：没有 Content-Length 时用 keep-alive，浏览器/代理会一直等连接关闭，
        # 导致流式内容被缓冲、界面迟迟不显示。改成 close，写完就断。
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

    def _sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()

    # ── GET ────────────────────────────────────────────────────────────────
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/health":
            bd = STATE["bd"]
            self._json(200, {
                "ok": True,
                "mode": STATE["mode"],
                "bd": bool(bd and bd.poll() is None),
                "ar": bool(_pids("llama-server")),
                "modes": {k: v["label"] for k, v in MODES.items()},
            })
            return
        rel = "index.html" if p in ("/", "") else p.lstrip("/")
        fp = os.path.normpath(os.path.join(WEB, rel))
        if not fp.startswith(WEB) or not os.path.isfile(fp):
            self._send(404, b"not found", "text/plain")
            return
        ext = os.path.splitext(fp)[1].lower()
        ctype = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
                 ".png": "image/png", ".ico": "image/x-icon"}.get(ext, "application/octet-stream")
        with open(fp, "rb") as f:
            self._send(200, f.read(), ctype)

    # ── POST ───────────────────────────────────────────────────────────────
    def do_POST(self):
        p = self.path.split("?")[0]
        req = self._body()

        if p == "/api/mode":
            mode = (req.get("mode") or "bd3").lower()
            with LOCK:
                ok, m = switch(mode)
            self._json(200, {"ok": ok, "mode": m, "label": MODES.get(m, {}).get("label", m)})
            return

        if p == "/api/diffuse":
            prompt = (req.get("prompt") or "").strip()
            if not prompt:
                self._json(400, {"error": "empty prompt"})
                return
            self._diffuse(prompt, int(req.get("steps") or 512))
            return

        if p == "/api/chat":
            self._chat(req)
            return

        self._json(404, {"error": "not found"})

    # ── BD 流式 ────────────────────────────────────────────────────────────
    def _diffuse(self, prompt, n):
        with LOCK:
            bd = STATE["bd"]
            if not bd or bd.poll() is not None:
                ok, _ = switch(STATE["mode"] or "bd2")
                bd = STATE["bd"]
                if not ok or not bd:
                    self._json(503, {"error": "bd not running"})
                    return
            try:
                bd.stdin.write(prompt.replace("\n", " ") + "\n")
                bd.stdin.flush()
            except Exception as e:
                self._json(500, {"error": f"stdin: {e}"})
                return

            self._sse_head()
            t0 = time.time()
            while True:
                line = bd.stdout.readline()
                if not line:
                    self._sse({"error": "bd exited"})
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                if "t" in j:
                    self._sse({"delta": j["t"]})
                elif j.get("done"):
                    self._sse({"done": True, "tokens": j.get("tokens"),
                               "seconds": round(time.time() - t0, 2)})
                    break
                elif "error" in j:
                    self._sse({"error": j["error"]})
                    break
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            try:
                self.wfile.flush()
                self.connection.shutdown(1)
            except Exception:
                pass

    # ── AR 流式（转发 llama-server）────────────────────────────────────────
    def _chat(self, req):
        if not STATE["ar"]:
            with LOCK:
                if not STATE["ar"]:
                    ok, _ = switch("ar")
                    if not ok:
                        self._json(503, {"error": "ar not running"})
                        return
        payload = json.dumps({
            "model": "Clover-35B-A3B",
            "messages": req.get("messages") or [],
            "stream": True,
            "max_tokens": int(req.get("max_tokens") or 512),
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": bool(req.get("think", True))},
        }).encode()
        rq = urllib.request.Request(f"http://127.0.0.1:{AR_PORT}/v1/chat/completions",
                                    data=payload, headers={"Content-Type": "application/json"})
        try:
            up = urllib.request.urlopen(rq, timeout=600)
        except Exception as e:
            self._json(502, {"error": f"upstream: {e}"})
            return
        self._sse_head()
        for raw in up:
            if raw:
                self.wfile.write(raw)
                self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        try:
            self.connection.shutdown(1)
        except Exception:
            pass


def main():
    print(f"[clover] http://127.0.0.1:{PORT}  model={MODEL} ctx={CTX}", flush=True)
    print("[clover] 首次请求会自动加载模型（约 60s）", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
