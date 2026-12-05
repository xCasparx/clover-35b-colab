import subprocess, time, json, re, statistics

BD = "/content/bd"
MODEL = "/content/models/clover.gguf"
ENV_LD = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"

PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."
N = 128


def run(args, label, timeout=1200):
    t0 = time.time()
    r = subprocess.run(
        f"LD_LIBRARY_PATH={ENV_LD} {BD} -m {MODEL} -ngl 99 -c 4096 -p '{PROMPT}' -n {N} {args}",
        shell=True, capture_output=True, text=True, timeout=timeout)
    wall = time.time() - t0
    err = r.stderr
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", err)
    ready = re.search(r"\[bd\] ready \(([^)]*)\)", err)
    out = r.stdout.strip()
    if not m:
        print(f"{label}: NO RESULT\n{err[-800:]}", flush=True)
        return None
    tok, blocks, steps, secs, tps = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4)), float(m.group(5))
    fwd_per_tok = (steps + blocks) / tok if tok else 0
    print(f"{label:22s} {tok:4d} tok  {blocks:3d} blk  {steps:4d} steps  "
          f"{steps/max(blocks,1):5.1f} st/blk  {fwd_per_tok:5.2f} fwd/tok  {tps:5.2f} tok/s", flush=True)
    return dict(label=label, tok=tok, blocks=blocks, steps=steps, secs=secs, tps=tps,
                st_per_blk=steps / max(blocks, 1), fwd_per_tok=fwd_per_tok,
                text=out, ready=ready.group(1) if ready else "")


print("=== BD baseline (steps=32, snapshot 模式) ===", flush=True)
r = run("", "baseline")
if r:
    print("\n  mode:", r["ready"], flush=True)
    print("  text:", r["text"][:300].replace("\n", " "), flush=True)
    print("  wall breakdown: %.1fs total, %.1fs in gen" % (r["secs"] + 40, r["secs"]), flush=True)
print("P0_BASE_DONE")
