import subprocess, re, os
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
ENV = dict(os.environ, LD_LIBRARY_PATH=LD)


def div(words):
    if len(words) < 8:
        return 1.0
    g = [" ".join(words[i:i + 4]) for i in range(len(words) - 3)]
    return len(set(g)) / max(1, len(g))


def dump(tag, t, nchunks=5):
    """全文分成 n 段，逐段打印多样性 + 片段，用于发现中段崩溃"""
    w = t.split()
    print(f"=== {tag} | {len(t)} chars / {len(w)} words ===", flush=True)
    if not w:
        print("  (空)", flush=True)
        return
    step = max(1, len(w) // nchunks)
    for i in range(nchunks):
        seg = w[i * step:(i + 1) * step] if i < nchunks - 1 else w[i * step:]
        if not seg:
            continue
        print(f"  [{i+1}/{nchunks}] 多样性 {div(seg):.3f} | {' '.join(seg[:34])}", flush=True)


CODE = ("Write a complete Python function merge_intervals(intervals) that merges overlapping "
        "intervals and returns the result sorted. Include a docstring and a few example calls.")
STORY = ("Write a short story about a lighthouse keeper who finds a message in a bottle.")

for tag, prompt, n in (("编程", CODE, 700), ("故事", STORY, 900)):
    args = ["/content/bds", "-m", "/content/models/clover.gguf", "-ngl", "99", "-c", "4096",
            "-p", prompt, "-n", str(n), "--snapshot", "--block", "2",
            "--joint", "0.50", "--commit-at", "99"]
    r = subprocess.run(args, capture_output=True, text=True, env=ENV, timeout=3600)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    if m:
        print(f"\n### {tag}: {m.group(2)} tok/s", flush=True)
    dump(tag, r.stdout.strip())
    print(f"  结构: def={'def ' in r.stdout} return={'return' in r.stdout} "
          f"indent={'\\n    ' in r.stdout}", flush=True)
print("FULL_DONE")
