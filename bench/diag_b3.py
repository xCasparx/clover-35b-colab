"""诊断 b3 为什么只出 142 词：是正常收尾还是被 EOG 截断。"""
import os, re, subprocess

BD = "/content/bd"
M = "/content/models/clover.gguf"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"
P = "Write_a_detailed_technical_explanation_of_how_a_database_index_works"

for label, args in (("b3", ["--block", "3"]), ("b2", ["--block", "2"])):
    cmd = [BD, "-m", M, "-ngl", "99", "-c", "4096", "-p", P,
           "-n", "1024", "--snapshot"] + args
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
    raw = r.stdout
    # 看原始输出里有没有 EOG token 的痕迹、有没有 think 标签
    has_think_open = "<think>" in raw
    has_think_close = "</think>" in raw
    body = re.sub(r"</?think>", "", raw).strip()
    w = body.split()
    print(f"\n===== {label} =====", flush=True)
    print(f"  原始长度 {len(raw)} 字符 | <think>={has_think_open} </think>={has_think_close} | "
          f"词数 {len(w)}", flush=True)
    print(f"  结尾 120 字: ...{body[-120:]!r}", flush=True)
    # 判断是否「正常收尾」：结尾有句号/代码块闭合
    tail = body[-40:]
    ends_ok = any(t in tail for t in (".", "。", "```", ")", "]"))
    print(f"  结尾是否有收束标点: {ends_ok}", flush=True)
    # 统计 stderr 里的信息
    for pat in ("tokens,", "capped", "repetition"):
        for line in r.stderr.splitlines():
            if pat in line:
                print(f"  [stderr] {line.strip()[:120]}", flush=True)

print("\nDIAG_DONE", flush=True)
