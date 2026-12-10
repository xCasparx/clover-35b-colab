"""验证 b2 vs b3 的长上下文能力。"""
import os, re, subprocess, sys, traceback

BD = "/content/bd"
M = "/content/models/clover.gguf"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
P = "Write_a_detailed_technical_explanation_of_how_a_database_index_works"

print("BD exists:", os.path.exists(BD), "| model:", os.path.exists(M),
      os.path.getsize(M) // 2**30 if os.path.exists(M) else 0, "GiB", flush=True)


def max_run(w):
    best = cur = 1
    for i in range(1, len(w)):
        cur = cur + 1 if w[i] == w[i - 1] else 1
        best = max(best, cur)
    return best


def seg_div(w):
    out, n = [], max(1, len(w) // 5)
    for i in range(5):
        seg = w[i * n:(i + 1) * n]
        g = [tuple(seg[j:j + 4]) for j in range(max(0, len(seg) - 3))]
        out.append(round(len(set(g)) / len(g), 3) if g else 1.0)
    return out


for label, args in (("b2", ["--block", "2"]), ("b3", ["--block", "3"])):
    for n in (1024, 2048):
        try:
            cmd = [BD, "-m", M, "-ngl", "99", "-c", "4096", "-p", P,
                   "-n", str(n), "--snapshot"] + args
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
            if r.returncode != 0:
                print(f"{label} n={n}: rc={r.returncode} | {r.stderr[-200:]}", flush=True)
                continue
            t = re.search(r"([\d.]+) tok/s", r.stderr)
            body = re.sub(r"</?think>", " ", r.stdout)
            w = body.split()
            print(f"{label} n={n} | {t.group(1) if t else '?':>6} tok/s | 词数 {len(w):4d} | "
                  f"最长重复 {max_run(w):3d} | 5段 {seg_div(w)}", flush=True)
            print(f"   TAIL: {' '.join(w[-12:])[:90]}", flush=True)
        except Exception:
            traceback.print_exc()

print("VERIFY_DONE", flush=True)
