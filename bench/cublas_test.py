import subprocess, re, os
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a short story about a lighthouse keeper who finds a message in a bottle."
for lbl, extra in (("MMQ (默认)      ", ""),
                   ("FORCE_CUBLAS    ", "GGML_CUDA_FORCE_CUBLAS=1 "),
                   ("FORCE_MMQ       ", "GGML_CUDA_FORCE_MMQ=1 ")):
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} {extra}/content/bd4 -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{P}\" -n 128 --snapshot --block 8 --joint 0.50",
                       shell=True, capture_output=True, text=True, timeout=2400)
    m = re.search(r"\[bd\] (\d+) tokens, (\d+) blocks, (\d+) steps, ([\d.]+)s, ([\d.]+) tok/s", r.stderr)
    if m:
        st = int(m.group(3))
        print(f"{lbl} {m.group(5):>6s} tok/s   {float(m.group(4))*1000/max(st,1):>5.0f} ms/step", flush=True)
    else:
        print(f"{lbl} FAILED {r.stderr[-160:]}", flush=True)
print("CUBLAS_DONE")
