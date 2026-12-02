#!/usr/bin/env python3
"""
Clover 本地壳 — 静态界面 + 流式代理（零依赖，只用标准库）。

    python3 server.py --port 8787 --upstream http://127.0.0.1:8080

浏览器只跟本机这个端口说话，由它转发到 SSH 隧道另一端的 llama-server，
这样既不踩 CORS，也能在一个地方统一处理断线 / 重连 / 加载状态。
"""
from __future__ import annotations

import argparse
import http.client
import json
import mimetypes
import os
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
UPSTREAM = "http://127.0.0.1:8080"
BD_UPSTREAM = "http://127.0.0.1:8889"
CACHE: dict[str, object] = {"model": None, "at": 0.0}
LOCK = threading.Lock()


def up_parts():
    u = urlparse(UPSTREAM)
    return u.hostname or "127.0.0.1", u.port or 8080


def bd_parts():
    u = urlparse(BD_UPSTREAM)
    return u.hostname or "127.0.0.1", u.port or 8889


def up_get(path: str, timeout: float = 3.0):
    host, port = up_parts()
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        c.request("GET", path)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def probe() -> dict:
    """Return {ok, state, model, detail} for the health endpoint."""
    try:
        st, body = up_get("/health", 2.5)
        if st == 200:
            model = CACHE.get("model")
            if not model or time.time() - float(CACHE["at"]) > 20:
                try:
                    s2, b2 = up_get("/v1/models", 2.5)
                    if s2 == 200:
                        data = json.loads(b2).get("data") or []
                        if data:
                            model = data[0].get("id")
                            CACHE.update(model=model, at=time.time())
                except Exception:
                    pass
            return {"ok": True, "state": "ready", "model": model or "Clover-35B-A3B"}
        if st == 503:
            return {"ok": False, "state": "loading", "detail": "模型加载中"}
        return {"ok": False, "state": "error", "detail": f"upstream {st}"}
    except Exception as e:
        return {"ok": False, "state": "down", "detail": type(e).__name__}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "CloverShell/1.0"

    def log_message(self, fmt, *a):  # keep the terminal quiet
        pass

    # ── helpers ────────────────────────────────────────────
    def _json(self, code: int, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _chunk(self, data: bytes):
        self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
        self.wfile.flush()

    def _end_chunks(self):
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except Exception:
            pass

    # ── routes ─────────────────────────────────────────────
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            self._json(200, probe())
            return
        if path == "/api/bd/health":
            host, port = bd_parts()
            try:
                c = http.client.HTTPConnection(host, port, timeout=4)
                c.request("GET", "/health")
                r = c.getresponse()
                data = r.read()
                c.close()
                self.send_response(r.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as e:
                self._json(503, {"ok": False, "error": str(e)})
            return
        if path == "/api/models":
            try:
                st, body = up_get("/v1/models", 3)
                self.send_response(st)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                self._json(503, {"error": str(e)})
            return
        self._static(path)

    def _static(self, path: str):
        if path in ("/", ""):
            path = "/index.html"
        safe = os.path.normpath(path).lstrip("/\\")
        full = os.path.join(ROOT, safe)
        if not os.path.abspath(full).startswith(os.path.abspath(ROOT)) or not os.path.isfile(full):
            self._json(404, {"error": "not found"})
            return
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        with open(full, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/mode":
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) or b"{}"
            host, port = bd_parts()
            try:
                c = http.client.HTTPConnection(host, port, timeout=600)
                c.request("POST", "/mode", body, {"Content-Type": "application/json"})
                r = c.getresponse()
                data = r.read()
                c.close()
            except Exception as e:
                self._json(503, {"error": "mode_switch_failed", "detail": str(e)})
                return
            self.send_response(r.status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/diffuse":
            self._diffuse()
            return
        if path != "/api/chat":
            self._json(404, {"error": "not found"})
            return

        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self._json(400, {"error": "bad json"})
            return

        think = bool(req.get("think", True))
        payload = {
            "messages": req.get("messages") or [],
            "stream": True,
            "temperature": float(req.get("temperature", 0.7)),
            "top_p": float(req.get("top_p", 0.8)),
            "top_k": int(req.get("top_k", 20)),
            "max_tokens": int(req.get("max_tokens", 2048)),
            "chat_template_kwargs": {"enable_thinking": think},
        }
        body = json.dumps(payload).encode()

        host, port = up_parts()
        conn = http.client.HTTPConnection(host, port, timeout=600)
        try:
            conn.request("POST", "/v1/chat/completions", body,
                         {"Content-Type": "application/json", "Accept": "text/event-stream"})
            resp = conn.getresponse()
        except Exception as e:
            conn.close()
            self._json(503, {"error": "upstream_unreachable", "detail": str(e)})
            return

        if resp.status != 200:
            detail = resp.read()[:800].decode("utf-8", "replace")
            conn.close()
            self._json(resp.status, {"error": "upstream_error", "detail": detail})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                if line.strip() == b"":
                    continue
                self._chunk(line if line.endswith(b"\n\n") else line + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass
            self._end_chunks()


    # ── 區塊擴散去噪 ────────────────────────────────────────
    def _diffuse(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self._json(400, {"error": "bad json"})
            return
        payload = json.dumps({
            "prompt": req.get("prompt") or "",
            "steps": int(req.get("steps", 32)),
            "block": int(req.get("block", 32)),
        }).encode()
        host, port = bd_parts()
        try:
            c = http.client.HTTPConnection(host, port, timeout=900)
            c.request("POST", "/diffuse", payload, {"Content-Type": "application/json"})
            r = c.getresponse()
            body = r.read()
            c.close()
        except Exception as e:
            self._json(503, {"error": "diffuse_unavailable", "detail": str(e)})
            return
        self.send_response(r.status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    global UPSTREAM, BD_UPSTREAM
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--upstream", default=os.environ.get("CLOVER_UPSTREAM", UPSTREAM))
    ap.add_argument("--bd-upstream", default=os.environ.get("CLOVER_BD_UPSTREAM", BD_UPSTREAM))
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    UPSTREAM = a.upstream
    BD_UPSTREAM = a.bd_upstream
    srv = Server((a.host, a.port), Handler)
    print(f"  Clover shell  →  http://{a.host}:{a.port}")
    print(f"  upstream      →  {UPSTREAM}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  bye")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
