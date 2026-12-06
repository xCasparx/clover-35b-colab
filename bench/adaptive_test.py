import subprocess, re
B = "/content/cs2/build/bin"


def sh(c, t=600):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)


sh("rm -rf /tmp/rd && mkdir -p /tmp/rd && curl -sL https://codeload.github.com/xCasparx/"
   "clover-35b-colab/tar.gz/refs/heads/main | tar xz -C /tmp/rd")
rc, o = sh(f"g++ -O3 -march=native -std=c++17 /tmp/rd/clover-35b-colab-main/app/bd.cpp "
           f"-I/tmp/src/ggml/include -I/tmp/src/include -L{B} -lllama -lggml -lggml-base "
           f"-lggml-cpu -Wl,-rpath,{B} -o /content/bda")
print("build rc=", rc, "" if rc == 0 else o[-300:], flush=True)

LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
CFG = [
    ("blk8  base", "--block 8 --joint 0.50"),
    ("blk8  adapt2", "--block 8 --joint 0.50 --adaptive 2"),
    ("blk16 adapt2", "--block 16 --joint 0.50 --adaptive 2"),
    ("blk64 base", "--block 64 --joint 0.50"),
]
for lbl, args in CFG:
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bda -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n 256 --snapshot {args}",
                       shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    st = re.search(r"steps/block: ([^\n]+)", r.stderr)
    if m:
        print(f"{lbl:<13s} {m.group(2):>6s} tok/s | {st.group(1) if st else '?'}", flush=True)
        print("   TAIL:", r.stdout.strip()[-100:].replace("\n", " "), flush=True)
    else:
        print(f"{lbl:<13s} FAILED {r.stderr[-120:]}", flush=True)
print("ADAPT_DONE")
