import subprocess, re
B = "/content/cs2/build/bin"


def sh(c, t=600):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)


sh("rm -rf /tmp/rd && mkdir -p /tmp/rd && curl -sL https://codeload.github.com/xCasparx/"
   "clover-35b-colab/tar.gz/refs/heads/main | tar xz -C /tmp/rd")
rc, o = sh(f"g++ -O3 -march=native -std=c++17 /tmp/rd/clover-35b-colab-main/app/bd.cpp "
           f"-I/tmp/src/ggml/include -I/tmp/src/include -L{B} -lllama -lggml -lggml-base "
           f"-lggml-cpu -Wl,-rpath,{B} -o /content/bdk")
print("build rc=", rc, "" if rc == 0 else o[-300:], flush=True)

LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
print(f"{'logit_k':>7s} {'tok/s':>7s} {'fwd ms':>7s} {'steps':>6s}")
for k in (8, 4, 2, 1):
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bdk -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n 128 --snapshot --block 8 --joint 0.50 "
                       f"--logit-k {k}", shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    f = re.search(r"fwd ([\d.]+) \|", r.stderr)
    st = re.search(r"(\d+) steps", r.stderr)
    if m:
        print(f"{k:>7d} {m.group(2):>7s} {f.group(1) if f else '?':>7s} {st.group(1) if st else '?':>6s}", flush=True)
    else:
        print(f"{k:>7d} FAILED", flush=True)
print("LOGITK_DONE")
