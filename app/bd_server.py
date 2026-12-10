#!/usr/bin/env python3
"""Colab 端：区块扩散去噪服务（自己写的 clover-bd），并负责在 AR / BD 两种后端间切换。

T4 只有 16GB，模型 12.3GB —— 两个后端不能同时驻留，所以按需切换（各约 60s 加载）。

    POST /diffuse {"prompt": "...", "steps": 192}
    POST /mode    {"mode": "ar" | "bd"}
    GET  /health
"""
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = os.environ.get("CLOVER_MODEL", "/content/models/miniplus.gguf")
# MiniPlus (3.41bpw) 是 NanoPlus 的上位替代：同配置更快、同速度质量更好
BLOCK = os.environ.get("CLOVER_BLOCK", "3")   # b3 是拐点：512/1024 token 都干净
CTX = os.environ.get("CLOVER_CTX", "2048")   # MiniPlus 13.74GiB，-c 4096 会 OOM
BD_BIN = "/content/bd"
AR_BIN = "/content/cs2/build/bin/llama-server"
LIBPATH = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
PORT = 8889

ENV = dict(os.environ)
ENV["LD_LIBRARY_PATH"] = LIBPATH
# CUDA Graph 在块扩散里反而更慢：out_ids/位置每步都变，图每步重捕获。
# 实测禁用后 fwd 38.6 -> 29.5 ms。
ENV.setdefault("GGML_CUDA_DISABLE_GRAPHS", "1")

LOCK = threading.Lock()
STATE = {"bd": None, "ar": False}   # bd: Popen


def _pids(name):
    r = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.strip()]


def stop_all():
    for p in ("llama-server", "bd"):
        subprocess.run(["pkill", "-x", p], capture_output=True)
    for _ in range(20):
        if not _pids("llama-server") and not _pids("bd"):
            break
        time.sleep(0.5)


def start_ar():
    if _pids("llama-server"):
        STATE["ar"] = True
        return True
    stop_all()
    cmd = [AR_BIN, "-m", MODEL, "-ngl", "99", "-c", "8192", "-fa", "on", "--jinja",
           "--alias", "Clover-35B-A3B", "--host", "127.0.0.1", "--port", "8888",
           "-t", "2", "--no-warmup"]
    subprocess.Popen(cmd, env=ENV, stdout=open("/content/ar.log", "wb"),
                     stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(90):
        time.sleep(2)
        r = subprocess.run("curl -s -o /dev/null -w '%{http_code}' --max-time 2 "
                           "http://127.0.0.1:8888/health", shell=True, capture_output=True, text=True)
        if r.stdout.strip() == "200":
            STATE["ar"] = True
            return True
    return False


def start_bd():
    p = STATE["bd"]
    if p and p.poll() is None:
        return True
    stop_all()
    STATE["ar"] = False
    cmd = [BD_BIN, "-m", MODEL, "--serve", "-c", CTX, "-ngl", "99", "--block", BLOCK]
    p = subprocess.Popen(cmd, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open("/content/bd.log", "wb"), text=True, bufsize=1,
                         start_new_session=True)
    STATE["bd"] = p
    # 等模型加载完（bd 起来后 stderr 会写 ready，这里简单等进程存活）
    for _ in range(90):
        time.sleep(2)
        if p.poll() is not None:
            STATE["bd"] = None
            return False
        if "ready" in open("/content/bd.log", errors="replace").read()[-400:]:
            return True
    return True


def diffuse(prompt, n=192):
    with LOCK:
        if not start_bd():
            return {"error": "bd_start_failed"}
        p = STATE["bd"]
        try:
            p.stdin.write(prompt.replace("\n", " ") + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                STATE["bd"] = None
                return {"error": "bd_no_output"}
            return json.loads(line)
        except Exception as e:
            STATE["bd"] = None
            return {"error": "bd_exception", "detail": str(e)}


def split_think(text):
    """把 <think>...</think> 拆成 thinking / content"""
    if "<think>" in text:
        i = text.find("<think>")
        j = text.find("</think>")
        if j > i:
            return text[i + 7:j].strip(), text[j + 8:].strip()
        # 没有闭合（被 max tokens 截断）——整段都算思考
        return text[i + 7:].strip(), ""
    return "", text


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _j(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def do_GET(self):
        if self.path.startswith("/health"):
            p = STATE["bd"]
            self._j(200, {
                "ok": True,
                "bd": bool(p and p.poll() is None),
                "ar": bool(_pids("llama-server")),
                "bin": os.path.exists(BD_BIN),
            })
        else:
            self._j(404, {"error": "not found"})

    def do_POST(self):
        if self.path.startswith("/diffuse"):
            req = self._body()
            prompt = (req.get("prompt") or "").strip()
            if not prompt:
                self._j(400, {"error": "empty prompt"})
                return
            t0 = time.time()
            res = diffuse(prompt, int(req.get("steps", 192)))
            if "text" in res:
                think, body = split_think(res["text"])
                res["thinking"] = think
                res["text"] = body
            res.setdefault("wall", round(time.time() - t0, 1))
            self._j(200 if "text" in res else 500, res)
            return
        if self.path.startswith("/mode"):
            req = self._body()
            mode = (req.get("mode") or "ar").lower()
            with LOCK:
                ok = start_ar() if mode == "ar" else start_bd()
            self._j(200, {"ok": ok, "mode": mode})
            return
        self._j(404, {"error": "not found"})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
