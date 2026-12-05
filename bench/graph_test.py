import subprocess, re, os
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
print("binary:", os.path.exists("/content/bd4"), flush=True)
for lbl, env_extra in (("graphs ON ", ""), ("graphs OFF", "GGML_CUDA_DISABLE_GRAPHS=1 ")):
    env = f"LD_LIBRARY_PATH={LD} {env_extra}"
    r = subprocess.run(f"{env} /content/bd4 -m /content/models/clover.gguf -ngl 99 -c 4096 "
                       f"-p \"{P}\" -n 128 --snapshot --block 8 --joint 0.50",
                       shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", r.stderr)
    if m:
        st = int(m.group(3))
        print(f"{lbl}  {m.group(5):>6s} tok/s   {float(m.group(4))*1000/max(st,1):>5.0f} ms/step  "
              f"({st} steps)", flush=True)
    else:
        print(f"{lbl} FAILED {r.stderr[-200:]}", flush=True)
print("GRAPH_DONE")
