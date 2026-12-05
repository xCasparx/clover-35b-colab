import subprocess, time, re, json

BD = "/content/bd"
MODEL = "/content/models/clover.gguf"
LD = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."
N = 96

CFGS = [
    ("replay  steps=32", "--replay"),
    ("snapshot steps=32", "--snapshot"),
    ("snapshot steps=8", "--snapshot --steps 8"),
    ("snapshot steps=6", "--snapshot --steps 6"),
    ("snapshot steps=4", "--snapshot --steps 4"),
]

print(f"{'config':22s} {'tok':>4s} {'blk':>4s} {'steps':>6s} {'st/blk':>7s} {'fwd/tok':>8s} {'tok/s':>7s}", flush=True)
res = []
for label, args in CFGS:
    t0 = time.time()
    try:
        r = subprocess.run(f"LD_LIBRARY_PATH={LD} {BD} -m {MODEL} -ngl 99 -c 4096 "
                           f"-p '{PROMPT}' -n {N} {args}",
                           shell=True, capture_output=True, text=True, timeout=1500)
    except subprocess.TimeoutExpired:
        print(f"{label:22s} TIMEOUT", flush=True)
        continue
    err, out = r.stderr, r.stdout.strip()
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", err)
    if not m:
        print(f"{label:22s} FAILED {err[-200:]}", flush=True)
        continue
    tok, blk, steps, secs, tps = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4)), float(m.group(5))
    fpt = (steps + blk) / max(tok, 1)
    print(f"{label:22s} {tok:4d} {blk:4d} {steps:6d} {steps/max(blk,1):7.1f} {fpt:8.2f} {tps:7.2f}", flush=True)
    res.append(dict(label=label, tok=tok, blk=blk, steps=steps, secs=secs, tps=tps, text=out))

print("\n=== 输出对比（前 120 字）===", flush=True)
for r in res:
    print(f"\n[{r['label']}]", flush=True)
    print("  " + r["text"][:120].replace("\n", " "), flush=True)
print("P1_GRID_DONE")
