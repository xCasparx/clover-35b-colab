"""把今天编译的二进制上传到 GitHub release，明天直接用，不用再编。

用法：GH_TOKEN=xxx python3 bench/upload_bin.py
"""
import json
import os
import subprocess

TOKEN = os.environ.get("GH_TOKEN", "")
REPO = "xCasparx/clover-35b-colab"
TAG = "bin-2026-12-09"

FILES = [
    ("/content/bd", "bd"),
    ("/tmp/src/build-diff/bin/llama-diffusion-cli", "llama-diffusion-cli"),
]


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True)


# 1) 建 release（已存在则复用）
r = sh(f'curl -s -X POST -H "Authorization: token {TOKEN}" '
       f'-H "Accept: application/vnd.github+json" '
       f'https://api.github.com/repos/{REPO}/releases '
       f'-d \'{{"tag_name":"{TAG}","name":"bin {TAG}","body":"bd (temp/rep-pen/steps/rs-seq) + llama-diffusion-cli"}}\'')
try:
    rel = json.loads(r.stdout)
    rid = rel.get("id")
except Exception:
    rid = None
if not rid:
    r = sh(f'curl -s -H "Authorization: token {TOKEN}" '
           f'https://api.github.com/repos/{REPO}/releases/tags/{TAG}')
    try:
        rid = json.loads(r.stdout).get("id")
    except Exception:
        rid = None
print("release id:", rid, flush=True)
if not rid:
    print(r.stdout[:400], flush=True)
    raise SystemExit(1)

# 2) 上传资产
for path, name in FILES:
    if not os.path.exists(path):
        print("跳过（不存在）:", path, flush=True)
        continue
    sz = os.path.getsize(path)
    print(f"上传 {name} ({sz/2**20:.1f} MiB)", flush=True)
    r = sh(f'curl -s -X POST -H "Authorization: token {TOKEN}" '
           f'-H "Content-Type: application/octet-stream" '
           f'--data-binary @"{path}" '
           f'"https://uploads.github.com/repos/{REPO}/releases/{rid}/assets?name={name}"')
    try:
        j = json.loads(r.stdout)
        print("  ->", j.get("browser_download_url") or j.get("message"), flush=True)
    except Exception:
        print("  ->", r.stdout[:200], flush=True)

print("UPLOAD_DONE", flush=True)
