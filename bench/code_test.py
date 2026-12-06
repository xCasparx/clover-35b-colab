import subprocess, re, os
B = "/content/cs2/build/bin"
LD = f"{B}:/usr/local/cuda-13.0/compat"
ENV = dict(os.environ, LD_LIBRARY_PATH=LD)

PROMPTS = [
    ("py-merge", "Write a complete Python function merge_intervals(intervals) that merges "
                 "overlapping intervals and returns the result sorted. Include a docstring "
                 "and a few example calls."),
    ("py-fizz", "Write a Python function that prints the FizzBuzz sequence from 1 to n. "
                "Explain the logic briefly, then give the code."),
]

for tag, prompt in PROMPTS:
    # 用参数列表，避免 shell 引号/反引号问题
    args = [f"{B}/bd" if os.path.exists(f"{B}/bd") else "/content/bds",
            "-m", "/content/models/clover.gguf", "-ngl", "99", "-c", "4096",
            "-p", prompt, "-n", "700", "--snapshot", "--block", "2",
            "--joint", "0.50", "--commit-at", "99"]
    r = subprocess.run(args, capture_output=True, text=True, env=ENV, timeout=3600)
    t = r.stdout.strip()
    m = re.search(r"\[bd\] (\d+) tokens.*?([\d.]+) tok/s", r.stderr)
    print(f"=== {tag} ===", flush=True)
    if m:
        print(f"  {m.group(2)} tok/s | {len(t)} chars", flush=True)
    print("  HEAD:", t[:300].replace("\n", " "), flush=True)
    print("  TAIL:", t[-300:].replace("\n", " "), flush=True)
    has_def = "def " in t
    has_ret = "return" in t
    has_indent = "\n    " in t
    print(f"  结构: def={has_def} return={has_ret} indent={has_indent}", flush=True)
print("CODE_DONE")
