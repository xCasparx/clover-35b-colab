import subprocess, re
B = "/content/cs2/build/bin"


def diversity(t):
    w = t.split()
    if len(w) < 8:
        return 1.0
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(g)) / max(1, len(g))


LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
print(f"{'joint':>8s} {'tok/s':>7s} {'chars':>6s} {'多样性':>7s} {'steps/blk':>24s}")
for j in ("0.50", "0.10", "0.01", "0.001"):
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bds -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n 512 --snapshot --block 2 --joint {j} --commit-at 99",
                       shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    st = re.search(r"steps/block: ([^\n]+?)\s*\|", r.stderr)
    t = r.stdout.strip()
    if m:
        print(f"{j:>8s} {m.group(2):>7s} {len(t):>6d} {diversity(t):>7.3f}  "
              f"{st.group(1) if st else '?':>24s}", flush=True)
        print("   TAIL:", t[-110:].replace("\n", " "), flush=True)
    else:
        print(f"{j:>8s} FAILED", flush=True)
print("ONE_DONE")
