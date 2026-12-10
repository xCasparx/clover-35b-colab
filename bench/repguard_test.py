"""b3 + --rep-guard：能不能救回两个退化提示。"""
import os, re, subprocess

BD = "/content/bd"
M = "/content/models/clover.gguf"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"

CASES = [
    ("技术解释", "Write_a_detailed_technical_explanation_of_how_a_database_index_works"),
    ("故事", "Write_a_short_story_about_a_lighthouse_keeper_who_finds_a_message_in_a_bottle"),
]


def periodicity(s, tail=600):
    t = s[-tail:] if len(s) > tail else s
    best_k, best_r = 0, 0.0
    for k in range(1, 41):
        if len(t) <= k + 50:
            break
        r = sum(1 for i in range(k, len(t)) if t[i] == t[i - k]) / (len(t) - k)
        if r > best_r:
            best_r, best_k = r, k
    return best_k, round(best_r, 3)


for label, args in (("b3 无守卫", ["--block", "3"]),
                    ("b3 +rep-guard1", ["--block", "3", "--rep-guard", "1"]),
                    ("b3 +rep-guard2", ["--block", "3", "--rep-guard", "2"])):
    for pname, prompt in CASES:
        cmd = [BD, "-m", M, "-ngl", "99", "-c", "4096", "-p", prompt,
               "-n", "1024", "--snapshot"] + args
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
        t = re.search(r"([\d.]+) tok/s", r.stderr)
        body = re.sub(r"</?think>", "", r.stdout).strip()
        k, ratio = periodicity(body)
        retries = r.stderr.count("repetition detected")
        print(f"{label:<16} {pname:<8} | {t.group(1) if t else '?':>6} tok/s | {len(body):5d} 字符 | "
              f"k={k:2d} {ratio:.2f} | {'✗' if ratio > 0.8 else '✓'} | 重试 {retries} 次", flush=True)

print("\nREPGUARD_DONE", flush=True)
