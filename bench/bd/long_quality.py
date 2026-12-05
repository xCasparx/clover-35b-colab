import subprocess

B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"

r = subprocess.run(
    f"LD_LIBRARY_PATH={LD} /content/bd -m /content/models/clover.gguf -ngl 99 -c 4096 "
    f"-p 'Write a short story about a lighthouse keeper who finds a message in a bottle.' "
    f"-n 256 --snapshot",
    shell=True, capture_output=True, text=True, timeout=2400)

print("=== stderr (全部) ===", flush=True)
for line in r.stderr.splitlines():
    print(" ", line[:160], flush=True)

print("\n=== stdout (生成文本，前 700 字) ===", flush=True)
print(r.stdout[:700], flush=True)
print("LONG_DONE")
