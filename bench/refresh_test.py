"""每 N 块刷新一次：摊薄刷新成本。"""
import os, re, subprocess

BD = "/content/bd"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
P = "Explain_the_difference_between_a_list_and_a_tuple_in_Python"


def max_run(w):
    best = cur = 1
    for i in range(1, len(w)):
        cur = cur + 1 if w[i] == w[i - 1] else 1
        best = max(best, cur)
    return best


for label, args in (("每块刷(基线)", ["--block", "2", "--steps", "1"]),
                    ("每2块刷", ["--block", "2", "--steps", "1", "--refresh-every", "2"]),
                    ("每4块刷", ["--block", "2", "--steps", "1", "--refresh-every", "4"]),
                    ("每8块刷", ["--block", "2", "--steps", "1", "--refresh-every", "8"])):
    cmd = [BD, "-m", "/content/models/clover.gguf", "-ngl", "99", "-c", "4096",
           "-p", P, "-n", "400", "--snapshot"] + args
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    t = re.search(r"([\d.]+) tok/s", r.stderr)
    body = re.sub(r"</?think>", " ", r.stdout)
    w = body.split()
    print(f"{label:<14} | {t.group(1) if t else '?':>6} tok/s | 词数 {len(w):3d} | 最长重复 {max_run(w):3d}", flush=True)
    print(f"   TAIL: {' '.join(w[-14:])[:100]}", flush=True)

print("\nREFRESH_TEST_DONE", flush=True)
