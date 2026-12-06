import subprocess, re
B = "/content/cs2/build/bin"


def div(t):
    w = t.split()
    if len(w) < 8:
        return 1.0
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(g)) / max(1, len(g))


LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
print(f"{'cfg':<22s} {'tok/s':>7s} {'chars':>6s} {'多样性':>7s} {'steps':>18s}")
for j, f in (("0.001", "0"), ("0.001", "0.30"), ("0.001", "0.45"), ("0.001", "0.60")):
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bds -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n 512 --snapshot --block 2 "
                       f"--joint {j} --floor {f} --commit-at 99",
                       shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    st = re.search(r"steps/block: ([^\n]+?)\s*\|", r.stderr)
    t = r.stdout.strip()
    if m:
        print(f"joint{j} floor{f:<6s} {m.group(2):>7s} {len(t):>6d} {div(t):>7.3f}  {st.group(1) if st else '?':>18s}", flush=True)
        print("   TAIL:", t[-100:].replace("\n", " "), flush=True)
    else:
        print(f"joint{j} floor{f} FAILED", flush=True)
print("FLOOR_DONE")
