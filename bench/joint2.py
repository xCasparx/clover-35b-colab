import subprocess, re
B = "/content/cs2/build/bin"


def rep_score(t):
    """4-gram 多样性 = 去重后数量 / 总数。正常文本 ~0.95+，循环退化会明显偏低。
    只抓「连续相同」是抓不到 a b a b 这种周期循环的。"""
    w = t.split()
    if len(w) < 8:
        return 1.0
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(g)) / max(1, len(g))


LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
print(f"{'cfg':<16s} {'tok/s':>7s} {'chars':>6s} {'多样性':>7s} {'steps/blk':>22s}")
for j in ("0.50", "0.30", "0.15"):
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bds -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n 512 --snapshot --block 2 --joint {j} --commit-at 99",
                       shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    st = re.search(r"steps/block: ([^\n]+?)\s*\|", r.stderr)
    t = r.stdout.strip()
    if m:
        print(f"joint={j:<10s} {m.group(2):>7s} {len(t):>6d} {rep_score(t):>7.3f}  "
              f"{st.group(1) if st else '?':>22s}", flush=True)
        print("   TAIL:", t[-110:].replace("\n", " "), flush=True)
    else:
        print(f"joint={j} FAILED", flush=True)
print("J2_DONE")
