import subprocess, re, os
B = "/content/cs2/build/bin"


def sh(c, t=900):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)


if not os.path.exists("/tmp/lcpp/ggml/include/ggml.h"):
    sh("curl -sL --max-time 400 -o /tmp/lc.tgz https://codeload.github.com/ggml-org/llama.cpp/"
       "tar.gz/4838ffb0c8ade92f34d9157deea38d92758ab824")
    sh("rm -rf /tmp/lcpp && mkdir -p /tmp/lcpp && tar xzf /tmp/lc.tgz -C /tmp/lcpp --strip-components=1")
print("headers:", os.path.exists("/tmp/lcpp/ggml/include/ggml.h"), flush=True)

sh("rm -rf /tmp/rd && mkdir -p /tmp/rd && curl -sL https://codeload.github.com/xCasparx/"
   "clover-35b-colab/tar.gz/refs/heads/main | tar xz -C /tmp/rd")
rc, out = sh(f"g++ -O2 -std=c++17 /tmp/rd/clover-35b-colab-main/app/bd.cpp "
             f"-I/tmp/lcpp/ggml/include -I/tmp/lcpp/include -L{B} -lllama -lggml -lggml-base "
             f"-lggml-cpu -Wl,-rpath,{B} -o /content/bd2")
print("build rc=", rc, "" if rc == 0 else out[-400:], flush=True)

LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
for j in ("0.50", "0.30", "0.15"):
    r = subprocess.run(f"LD_LIBRARY_PATH={LD} /content/bd2 -m /content/models/clover.gguf -ngl 99 "
                       f"-c 4096 -p \"{P}\" -n 384 --snapshot --block 8 --joint {j}",
                       shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", r.stderr)
    t = r.stdout.strip()
    if m:
        st = int(m.group(3)); nb = int(m.group(2))
        print(f"joint={j}  {m.group(5):>6s} tok/s  {st:>4d} steps  {st/max(nb,1):>4.1f} st/blk  "
              f"{len(t):>5d} chars", flush=True)
        print("   HEAD:", t[:100].replace("\n", " "), flush=True)
        print("   TAIL:", t[-100:].replace("\n", " "), flush=True)
    else:
        print(f"joint={j} FAILED {r.stderr[-150:]}", flush=True)
print("JOINT_DONE")
