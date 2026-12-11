"""可靠性测试：多提示词 × b2/b3，用「字符级周期性」指标抓退化。

之前的教训：词数 / 4-gram 多样性都抓不到 `plainplainplain...` 这种无空格重复。
这里改用周期性检测：对尾部的 k=1..40，若 s[i]==s[i-k] 的比例 > 0.8，判定为退化。
"""
import os, re, subprocess

BD = "/content/bd"
M = "/content/models/clover.gguf"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = "/content/cs2/build/bin:/usr/local/cuda-13.0/compat"

PROMPTS = [
    ("技术解释", "Write_a_detailed_technical_explanation_of_how_a_database_index_works"),
    ("Python对比", "Explain_the_difference_between_a_list_and_a_tuple_in_Python"),
    ("写代码", "Write_a_Python_function_that_merges_overlapping_intervals"),
    ("故事", "Write_a_short_story_about_a_lighthouse_keeper_who_finds_a_message_in_a_bottle"),
]


def periodicity(s, tail=600):
    """返回 (最强的周期 k, 该周期下的匹配率)。匹配率 >0.8 视为退化。"""
    t = s[-tail:] if len(s) > tail else s
    best_k, best_r = 0, 0.0
    for k in range(1, 41):
        if len(t) <= k + 50:
            break
        same = sum(1 for i in range(k, len(t)) if t[i] == t[i - k])
        r = same / (len(t) - k)
        if r > best_r:
            best_r, best_k = r, k
    return best_k, round(best_r, 3)


for label, args in (("b2", ["--block", "2"]), ("b3", ["--block", "3"])):
    print(f"\n########## {label} ##########", flush=True)
    for pname, prompt in PROMPTS:
        cmd = [BD, "-m", M, "-ngl", "99", "-c", "2048", "-p", prompt,
               "-n", "1024", "--snapshot"] + args
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
        t = re.search(r"([\d.]+) tok/s", r.stderr)
        raw = r.stdout
        body = re.sub(r"</?think>", "", raw).strip()
        k, ratio = periodicity(body)
        bad = ratio > 0.80
        # 同时看结尾是否收束（句号/代码块）
        tail40 = body[-40:]
        closed = any(x in tail40 for x in (".", "。", "```", ")", "]"))
        print(f"  {pname:<10} | {t.group(1) if t else '?':>6} tok/s | {len(body):5d} 字符 | "
              f"周期 k={k:2d} 匹配率 {ratio:.2f} | {'✗ 退化' if bad else '✓ 正常'}"
              f"{'' if closed else ' (结尾未收束)'}", flush=True)
        print(f"     尾: {body[-60:]!r}", flush=True)

print("\nRELIABILITY_DONE", flush=True)
