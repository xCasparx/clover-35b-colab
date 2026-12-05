import subprocess, re
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
for blk, st in ((16, 2), (16, 3), (16, 4), (32, 4), (32, 6)):
    r = subprocess.run(
        f"env LD_LIBRARY_PATH={LD} /content/bd4 -m /content/models/clover.gguf -ngl 99 "
        f"-c 4096 -p \"{P}\" -n 256 --snapshot --block {blk} --steps {st} --joint 0.50",
        shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", r.stderr)
    if m:
        t = r.stdout.strip()
        print(f"blk={blk:2d} steps={st}  {m.group(5):>6s} tok/s  {len(t):>5d} chars", flush=True)
        print("   TAIL:", t[-110:].replace("\n", " "), flush=True)
    else:
        print(f"blk={blk} steps={st} FAILED", flush=True)
print("BIG_DONE")
