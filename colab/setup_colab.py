"""
在 Colab 上部署 Clover（可重跑）。

两条路径：
  A. 有预编译包 → 直接下载（约 1 分钟）
  B. 没有 → 自己编（约 1 小时）

实测可行的配方（编译路径）：
  · 必须用作者分支 4838ffb（PR #31306 的 head），master 对这份 GGUF 的解读是错的
  · T4 是 sm_75，官方预编译包只到 sm_80+，只能自己编
  · 模板实例降到 -O1 编译，2 核 VM 上从数小时压到约 1 小时
  · Colab 的 8080 被它自己的 node 服务占用 → llama-server 跑 8888
  · 运行时需要 libcuda.so.1 → /usr/local/cuda-13.0/compat

用法（本机）:
    colab exec -s clover -f setup_colab.py          # 后台部署
    colab exec -s clover -f status_colab.py         # 看进度
"""
import os
import subprocess

COMMIT = "4838ffb0c8ade92f34d9157deea38d92758ab824"
GGUF = ("https://huggingface.co/IsValorum/Clover-35B-A3B-Preview-APEX-I-NanoPlus-V2.1-GGUF"
        "/resolve/main/Clover-35B-A3B-Preview.APEX-I-NanoPlus-V2.1.gguf")
BIN_URL = ("https://github.com/xCasparx/clover-35b-colab/releases/download/bin-t4"
           "/clover-bin-t4.tar.gz")
SRC = "/content/cs2"
CTX = os.environ.get("CLOVER_CTX", "8192")

BOOT = r"""#!/bin/bash
set -o pipefail
export PATH=/usr/local/cuda/bin:$PATH
exec > /content/setup.log 2>&1
step() { echo; echo "===== [$(date +%H:%M:%S)] $* ====="; }

cd /content || exit 1
mkdir -p /content/models __SRC__/build/bin

step "hardware"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

step "binaries (prebuilt first)"
if [ -x __SRC__/build/bin/llama-server ]; then
  echo "already present"
else
  curl -L --fail --retry 5 --retry-delay 2 --retry-all-errors -o /content/bin.tgz "__BINURL__" || true
  if [ -s /content/bin.tgz ]; then
    tar xzf /content/bin.tgz -C __SRC__/build/bin && echo "PREBUILT_OK"
  fi
fi

if [ ! -x __SRC__/build/bin/llama-server ]; then
  step "source @ __COMMIT__"
  if [ ! -d __SRC__/.git ]; then
    rm -rf __SRC__
    git init -q __SRC__
    cd __SRC__
    git remote add origin https://github.com/ggml-org/llama.cpp.git
    git fetch -q --depth 1 origin __COMMIT__ && git checkout -q FETCH_HEAD
    cd /content
  fi
  cd __SRC__ && echo "HEAD: $(git rev-parse --short HEAD)"

  step "patch (template instances -> -O1)"
  P=ggml/src/ggml-cuda/CMakeLists.txt
  if ! grep -q CLOVER_FAST_INST "$P"; then
python3 - <<'PY'
p = "ggml/src/ggml-cuda/CMakeLists.txt"
s = open(p).read()
anchor = '    file(GLOB   SRCS "template-instances/mmf*.cu")\n    list(APPEND GGML_SOURCES_CUDA ${SRCS})\n'
add = anchor + '''
    set(CLOVER_INST_SRCS "")
    file(GLOB CLOVER_INST_SRCS "template-instances/*.cu")
    set_source_files_properties(${CLOVER_INST_SRCS} PROPERTIES COMPILE_OPTIONS "-O1")
'''
if anchor in s:
    open(p, "w").write(s.replace(anchor, add))
    print("patched")
PY
  fi

  step "configure"
  cmake -S __SRC__ -B __SRC__/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -4

  step "build"
  cmake --build __SRC__/build -j"$(nproc)" --target llama-server
fi
test -x __SRC__/build/bin/llama-server && echo "BIN_OK"

step "model"
if [ ! -s /content/models/clover.gguf ]; then
  for i in 1 2 3 4 5 6; do
    curl -L --fail --retry 8 --retry-delay 3 --retry-all-errors -C - \
         -o /content/models/clover.gguf "__GGUF__" && break
    echo "download attempt $i failed"; sleep 4
  done
fi
ls -lh /content/models/

step "serve (port 8888)"
pkill -x llama-server 2>/dev/null; sleep 2
export LD_LIBRARY_PATH=__SRC__/build/bin:/usr/local/cuda-13.0/compat
nohup __SRC__/build/bin/llama-server \
  -m /content/models/clover.gguf \
  -ngl 99 -c __CTX__ -fa on --jinja --alias Clover-35B-A3B \
  --host 127.0.0.1 --port 8888 -t "$(nproc)" --no-warmup \
  > /content/server.log 2>&1 &
echo "pid $!"
sleep 20
tail -6 /content/server.log
echo "BOOT_DONE"
"""


def main():
    boot = (BOOT.replace("__COMMIT__", COMMIT).replace("__GGUF__", GGUF)
                .replace("__SRC__", SRC).replace("__CTX__", CTX)
                .replace("__BINURL__", BIN_URL))
    with open("/content/boot.sh", "w") as f:
        f.write(boot)
    os.chmod("/content/boot.sh", 0o755)
    subprocess.Popen("nohup bash /content/boot.sh > /dev/null 2>&1 &",
                     shell=True, start_new_session=True)
    print("bootstrap launched → /content/setup.log")


if __name__ == "__main__":
    main()
