import subprocess, re
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
print(f"{'block':>5s} {'tok/s':>7s} {'steps':>6s} {'ms/step':>8s} {'ms/tok':>7s}")
for blk in (1, 2, 4, 8, 16):
    r = subprocess.run(
        f"env LD_LIBRARY_PATH={LD} /content/bd4 -m /content/models/clover.gguf -ngl 99 "
        f"-c 4096 -p \"{P}\" -n 64 --snapshot --block {blk} --steps 1 --joint 0.99",
        shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", r.stderr)
    if m:
        tok = int(m.group(1)); st = int(m.group(3)); sec = float(m.group(4))
        print(f"{blk:>5d} {m.group(5):>7s} {st:>6d} {sec*1000/max(st,1):>8.0f} "
              f"{sec*1000/max(tok,1):>7.0f}", flush=True)
    else:
        print(f"{blk:>5d} FAILED {r.stderr[-100:]}", flush=True)
print("SCALE_DONE")
