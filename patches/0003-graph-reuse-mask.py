"""让 CUDA Graph 真正复用 —— 放开 attn mask 的 n_kv 检查。

问题链（阶段 5 实测）：
  1. graph_key = cgraph->nodes[0]（第一个张量的地址）
  2. llama.cpp 重建图 -> nodes[0] 换地址 -> 新 key -> 重新 capture
  3. 重建的原因是 llm_graph_input_attn_kv::can_reuse() 返回 false
  4. 其中 can_reuse_attn_mask() 里 `attn_mask.n_kv == mctx->get_n_kv()` 每步都不成立
     （n_kv 随生成增长）

  结果：293 次 kernel launch × 109μs = 31.9ms/次，CUDA Graph 本可压成 1 次。

用法：
    python3 0003-graph-reuse-mask.py /path/to/llama.cpp     # 该目录下应有 src/llama-graph.cpp
"""
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/src"
p = f"{root}/src/llama-graph.cpp"
try:
    s = open(p).read()
except FileNotFoundError:
    print(f"FAIL: {p} 不存在（llama.cpp 源码没下载？）")
    sys.exit(1)

if "[clover-bd]" in s:
    print("already patched, skip")
    sys.exit(0)

# 容错匹配：行首可能是 res &= / if (...) / 任意前缀，缩进也可能不同
pat = re.compile(r"^([ \t]*)(.*?)attn_mask\.n_kv == mctx->get_n_kv\(\)(.*)$", re.M)
m = pat.search(s)
if not m:
    # 打印上下文，方便定位
    print(f"FAIL: 在 {p} 里找不到 'attn_mask.n_kv == mctx->get_n_kv()'")
    idx = s.find("can_reuse_attn_mask")
    if idx >= 0:
        print("--- can_reuse_attn_mask 附近 ---")
        print(s[idx:idx + 1200])
    sys.exit(1)

indent, pre, post = m.group(1), m.group(2), m.group(3)
orig = m.group(0)
repl = (
    f"{indent}// [clover-bd] 原为：{orig.strip()}\n"
    f"{indent}// n_kv 随生成增长 -> can_reuse 每步失败 -> 图重建 -> CUDA Graph 重新捕获\n"
    f"{indent}// （每次 31.9ms，293 次 launch）。mask 按 n_ctx 分配，形状不随 n_kv 变，\n"
    f"{indent}// 只有内容变 —— 内容不影响图拓扑。\n"
    f"{indent}// 回退方法：删掉下面这行注释符号即可恢复原行为。\n"
    f"{indent}// {orig.strip()}"
)
s = s[:m.start()] + repl + s[m.end():]
open(p, "w").write(s)
print(f"patched {p}")
print(f"  replaced: {orig.strip()}")
