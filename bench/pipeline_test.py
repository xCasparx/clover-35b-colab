import subprocess, re
B = "/content/cs2/build/bin"


def sh(c, t=600):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)


sh("rm -rf /tmp/rd && mkdir -p /tmp/rd && curl -sL https://codeload.github.com/xCasparx/"
   "clover-35b-colab/tar.gz/refs/heads/main | tar xz -C /tmp/rd")
rc, o = sh(f"g++ -O3 -march=native -std=c++17 /tmp/rd/clover-35b-colab-main/app/bd.cpp "
           f"-I/tmp/src/ggml/include -I/tmp/src/include -L{B} -lllama -lggml -lggml-base "
           f"-lggml-cpu -Wl,-rpath,{B} -o /content/bdp")
print("build rc=", rc, "" if rc == 0 else o[-400:], flush=True)

LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
# 对照组：不加 --commit-at（默认 = cap-1，即 7）就是新行为；用 99 模拟旧行为
for lbl, extra in (("旧: 7步+refresh", "--commit-at 99"),
                   ("新: 6步+提交   ", "--commit-at 7"),
                   ("更激进: 5步+提交", "--commit-at 6")):
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bdp -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n 256 --snapshot --block 8 --joint 0.50 {extra}",
                       shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    st = re.search(r"steps/block: ([^\n]+)", r.stderr)
    if m:
        print(f"{lbl} {m.group(2):>6s} tok/s | {st.group(1) if st else '?'}", flush=True)
        print("   TAIL:", r.stdout.strip()[-110:].replace("\n", " "), flush=True)
    else:
        print(f"{lbl} FAILED {r.stderr[-150:]}", flush=True)
print("PIPE_DONE")
