import subprocess, re
B = "/content/cs2/build/bin"


def sh(c, t=600):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)


def rep_score(t):
    """最长重复 4-gram 连续次数 / 总 4-gram 数 —— 越大越退化"""
    w = t.split()
    if len(w) < 8:
        return 0.0
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    best, cur = 1, 1
    for i in range(1, len(g)):
        cur = cur + 1 if g[i] == g[i - 1] else 1
        best = max(best, cur)
    return best / max(1, len(g))


LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
for blk in (2, 4, 8):
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bds -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n 512 --snapshot --block {blk} --joint 0.50 "
                       f"--commit-at 99", shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    t = r.stdout.strip()
    if m:
        print(f"blk{blk:<2d} {m.group(2):>6s} tok/s  {len(t):>5d} chars  "
              f"重复度 {rep_score(t):.3f}", flush=True)
        print("   TAIL:", t[-120:].replace("\n", " "), flush=True)
    else:
        print(f"blk{blk} FAILED", flush=True)
print("Q512_DONE")
