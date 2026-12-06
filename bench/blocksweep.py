import subprocess, re
B = "/content/cs2/build/bin"


def sh(c, t=600):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)


sh("rm -rf /tmp/rd && mkdir -p /tmp/rd && curl -sL https://codeload.github.com/xCasparx/"
   "clover-35b-colab/tar.gz/refs/heads/main | tar xz -C /tmp/rd")
rc, o = sh(f"g++ -O3 -march=native -std=c++17 /tmp/rd/clover-35b-colab-main/app/bd.cpp "
           f"-I/tmp/src/ggml/include -I/tmp/src/include -L{B} -lllama -lggml -lggml-base "
           f"-lggml-cpu -Wl,-rpath,{B} -o /content/bds")
print("build rc=", rc, "" if rc == 0 else o[-300:], flush=True)

LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
print(f"{'blk':>4s} {'tok/s':>7s} {'ms/step':>8s} {'steps':>6s} {'chars':>6s}")
for blk in (2, 3, 4, 6):
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bds -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n 192 --snapshot --block {blk} --joint 0.50 "
                       f"--commit-at 99", shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", r.stderr)
    st = re.search(r"steps/block: ([^\n]+)", r.stderr)
    if m:
        nb, ns, sec = int(m.group(2)), int(m.group(3)), float(m.group(4))
        t = r.stdout.strip()
        print(f"{blk:>4d} {m.group(5):>7s} {sec*1000/ns:>8.0f} {ns:>6d} {len(t):>6d}  | {st.group(1) if st else ''}", flush=True)
        print(f"     TAIL: {t[-100:]}".replace("\n", " "), flush=True)
    else:
        print(f"{blk:>4d} FAILED {r.stderr[-120:]}", flush=True)
print("SWEEP_DONE")
