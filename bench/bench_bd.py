import argparse
import os
import re
import subprocess
import time

B = "/content/cs2/build/bin"
MODEL = "/content/models/clover.gguf"
DRAFT = "/content/models/qwen3-0.6b.gguf"
LD = f"{B}:/usr/local/cuda-13.0/compat"
PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."


def sh(cmd, timeout=2400):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def run_bd(args, n=192, bin_path="/content/bd", timeout=2400):
    """跑一次 bd，返回 (tok/s, steps, 耗时, 输出文本)。"""
    cmd = (f"env LD_LIBRARY_PATH={LD} {bin_path} -m {MODEL} -ngl 99 -c 4096 "
           f"-p \"{PROMPT}\" -n {n} {args}")
    t0 = time.time()
    rc, out = sh(cmd, timeout)
    wall = time.time() - t0
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", out)
    if not m:
        return None
    text = out.split("\n")[0] if "\n" in out else out
    return {
        "tok_s": float(m.group(5)),
        "steps": int(m.group(3)),
        "secs": float(m.group(4)),
        "wall": wall,
        "text": text[:400],
    }


def cmd_grid(args):
    """扫块大小 / 阈值 / 联合置信度 / 专家数。"""
    grid = [
        ("block 32", "--snapshot --joint 0.50 --block 32"),
        ("block 16", "--snapshot --joint 0.50 --block 16"),
        ("block 8", "--snapshot --joint 0.50 --block 8"),
        ("block 4", "--snapshot --joint 0.50 --block 4"),
        ("joint 0.50", "--snapshot --block 8 --joint 0.50"),
        ("joint 0.30", "--snapshot --block 8 --joint 0.30"),
        ("experts 4", "--snapshot --block 8 --joint 0.50 --experts 4"),
    ]
    print(f"{'config':<14s} {'tok/s':>7s} {'steps':>6s} {'secs':>7s}")
    for label, a in grid:
        r = run_bd(a)
        if r:
            print(f"{label:<14s} {r['tok_s']:>7.2f} {r['steps']:>6d} {r['secs']:>7.1f}", flush=True)
        else:
            print(f"{label:<14s} FAILED", flush=True)


def cmd_spec(args):
    """小模型推测解码（Qwen3-0.6B 草稿 + Clover 验证）。"""
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(3)

    def one(extra, label, port=8888):
        p = subprocess.Popen(
            [f"{B}/llama-server", "-m", MODEL, "-ngl", "99", "-c", "4096", "--jinja",
             "--host", "127.0.0.1", "--port", str(port), "--no-warmup",
             "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "2"] + extra,
            stdout=open(f"/content/srv_{label}.log", "w"), stderr=subprocess.STDOUT,
            env=dict(os.environ, LD_LIBRARY_PATH=LD), start_new_session=True)
        import json
        import statistics
        import urllib.request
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
            print(f"{label}: server failed", flush=True)
            return
        def gen(n=128):
            body = json.dumps({"prompt": PROMPT, "n_predict": n, "temperature": 0,
                               "cache_prompt": False, "stream": False}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                         headers={"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=900).read())
            t = d.get("timings", {})
            return t.get("predicted_n", 0) / max(t.get("predicted_ms", 1), 1) * 1000
        gen(16)
        v = [gen() for _ in range(2)]
        print(f"{label:<16s} {statistics.median(v):6.2f} tok/s", flush=True)
        p.kill()
        time.sleep(2)

    one([], "baseline")
    one(["-md", DRAFT, "-ngld", "99", "--spec-draft-n-max", "8", "--spec-draft-n-min", "4"], "spec 8")
    one(["-md", DRAFT, "-ngld", "99", "--spec-draft-n-max", "16", "--spec-draft-n-min", "4"], "spec 16")


def cmd_deploy(args):
    sh("python3 /content/clover-35b-colab-main/bench/redeploy.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "spec", "deploy"])
    a = ap.parse_args()
    {"grid": cmd_grid, "spec": cmd_spec, "deploy": cmd_deploy}[a.cmd](a)
