import subprocess, re
B = "/content/cs2/build/bin"


def sh(c, t=600):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)


sh("rm -rf /tmp/rd && mkdir -p /tmp/rd && curl -sL https://codeload.github.com/xCasparx/"
   "clover-35b-colab/tar.gz/refs/heads/main | tar xz -C /tmp/rd")
rc, o = sh(f"g++ -O3 -march=native -std=c++17 /tmp/rd/clover-35b-colab-main/app/bd.cpp "
           f"-I/tmp/src/ggml/include -I/tmp/src/include -L{B} -lllama -lggml -lggml-base "
           f"-lggml-cpu -Wl,-rpath,{B} -o /content/bdr2")
print("build rc=", rc, "" if rc == 0 else o[-300:], flush=True)

LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
for blk, n in ((8, 128), (8, 512)):
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bdr2 -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n {n} --snapshot --block {blk} --joint 0.50",
                       shell=True, capture_output=True, text=True, timeout=2400)
    print(f"--- block={blk} n={n} ---", flush=True)
    for line in r.stderr.splitlines():
        if "[bd]" in line:
            print("  ", line, flush=True)
    t = r.stdout.strip()
    print("   chars:", len(t), flush=True)
    print("   TAIL:", t[-120:].replace("\n", " "), flush=True)
print("REFR2_DONE")
