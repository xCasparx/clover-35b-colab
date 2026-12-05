import subprocess, re, os
B = "/content/cs2/build/bin"


def sh(c, t=900):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)


if not os.path.exists("/tmp/lcpp/ggml/include/ggml.h"):
    sh("curl -sL --max-time 400 -o /tmp/lc.tgz https://codeload.github.com/ggml-org/llama.cpp/"
       "tar.gz/4838ffb0c8ade92f34d9157deea38d92758ab824")
    sh("rm -rf /tmp/lcpp && mkdir -p /tmp/lcpp && tar xzf /tmp/lc.tgz -C /tmp/lcpp --strip-components=1")
sh("rm -rf /tmp/rd && mkdir -p /tmp/rd && curl -sL https://codeload.github.com/xCasparx/"
   "clover-35b-colab/tar.gz/refs/heads/main | tar xz -C /tmp/rd")
rc, out = sh(f"g++ -O3 -march=native -std=c++17 /tmp/rd/clover-35b-colab-main/app/bd.cpp "
             f"-I/tmp/lcpp/ggml/include -I/tmp/lcpp/include -L{B} -lllama -lggml -lggml-base "
             f"-lggml-cpu -Wl,-rpath,{B} -o /content/bd7")
print("build rc=", rc, "" if rc == 0 else out[-400:], flush=True)

LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bd7 -m /content/models/clover.gguf -ngl 99 "
                   f"-c 4096 -p \"{P}\" -n 128 --snapshot --block 8 --joint 0.50",
                   shell=True, capture_output=True, text=True, timeout=2400)
for line in r.stderr.splitlines():
    if "[bd]" in line:
        print("  ", line, flush=True)
print("CUT_DONE")
