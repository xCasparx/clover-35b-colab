import subprocess, re
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
CFG = [
    ("fa on  kv q8_0", "-fa on -ctk q8_0 -ctv q8_0"),
    ("fa on  kv f16 ", "-fa on -ctk f16 -ctv f16"),
    ("fa off kv f16 ", "-fa off -ctk f16 -ctv f16"),
    ("fa on  kv q4_0", "-fa on -ctk q4_0 -ctv q4_0"),
]
print(f"{'config':<16s} {'tok/s':>7s} {'ms/step':>8s}")
for lbl, kv in CFG:
    r = subprocess.run(
        f"env LD_LIBRARY_PATH={LD} /content/bd4 -m /content/models/clover.gguf -ngl 99 "
        f"-c 4096 {kv} -p \"{P}\" -n 128 --snapshot --block 8 --joint 0.50",
        shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", r.stderr)
    if m:
        st = int(m.group(3))
        print(f"{lbl:<16s} {m.group(5):>7s} {float(m.group(4))*1000/max(st,1):>8.0f}", flush=True)
    else:
        print(f"{lbl:<16s} FAILED {r.stderr[-120:]}", flush=True)
print("KV_DONE")
