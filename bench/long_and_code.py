import subprocess, re
B = "/content/cs2/build/bin"


def div(t):
    w = t.split()
    if len(w) < 8:
        return 1.0
    g = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(g)) / max(1, len(g))


LD = f"{B}:/usr/local/cuda-13.0/compat"
STORY = "Write a short story about a lighthouse keeper who finds a message in a bottle."
CODE = ("Write a complete Python function `merge_intervals(intervals)` that merges overlapping "
        "intervals and returns the result sorted. Include docstring and a few examples.")


def run(prompt, n, blk=2, joint="0.50", tag=""):
    esc = prompt.replace('"', '\\"')
    r = subprocess.run(f"env LD_LIBRARY_PATH={LD} /content/bds -m /content/models/clover.gguf "
                       f"-ngl 99 -c 4096 -p \"{esc}\" -n {n} --snapshot --block {blk} "
                       f"--joint {joint} --commit-at 99",
                       shell=True, capture_output=True, text=True, timeout=3600)
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    t = r.stdout.strip()
    print(f"=== {tag} n={n} ===", flush=True)
    if m:
        print(f"  {m.group(2)} tok/s | {len(t)} chars | 多样性 {div(t):.3f}", flush=True)
    print("  HEAD:", t[:260].replace("\n", " "), flush=True)
    print("  TAIL:", t[-260:].replace("\n", " "), flush=True)
    return t


# 1) 长文本：1536 token
run(STORY, 1536, tag="长故事")
# 2) 编程能力
code = run(CODE, 700, tag="编程")
# 3) 简单检查：有没有 def / return / 缩进
ok = ("def merge_intervals" in code) and ("return" in code)
print(f"  代码结构检查: def+return = {ok}", flush=True)
print("LC_DONE")
