import subprocess, re, os
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
P = "Write a story about the sea."

subprocess.run("apt-get install -y -q nsight-systems-cli >/dev/null 2>&1 || true", shell=True)
print("nsys:", subprocess.run("which nsys", shell=True, capture_output=True, text=True).stdout.strip() or "MISSING", flush=True)

for tag, n, blk in (("ar", 1, 8), ("blk8", 16, 8)):
    cmd = (f"nsys profile -o /content/{tag} --force-overwrite true --trace cuda,nvtx "
           f"env LD_LIBRARY_PATH={LD} /content/bd4 -m /content/models/clover.gguf -ngl 99 -c 4096 "
           f"-p \"{P}\" -n {n} --snapshot --block {blk} --joint 0.50")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=2400)
    print(f"[{tag}] rc={r.returncode}", flush=True)
    s = subprocess.run(f"nsys stats --report cuda_gpu_kern_sum --format csv /content/{tag}.nsys-rep",
                       shell=True, capture_output=True, text=True, timeout=600)
    lines = [l for l in s.stdout.splitlines() if l.count(",") >= 4]
    print(f"[{tag}] top kernels:", flush=True)
    for l in lines[:12]:
        print("   ", l[:150], flush=True)
print("NSYS_DONE")
