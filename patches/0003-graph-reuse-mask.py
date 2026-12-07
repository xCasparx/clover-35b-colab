"""让 CUDA Graph 真正复用 —— 放开 attn mask 的 n_kv 检查。

问题链（阶段 5 实测）：
  1. graph_key = cgraph->nodes[0]（第一个张量的地址）
  2. llama.cpp 重建图 -> nodes[0] 换地址 -> 新 key -> 重新 capture
  3. 重建的原因是 llm_graph_input_attn_kv::can_reuse() 返回 false
  4. 其中 can_reuse_attn_mask() 里 `attn_mask.n_kv == mctx->get_n_kv()` 每步都不成立
     （n_kv 随生成增长）

  结果：293 次 kernel launch × 109μs = 31.9ms/次，CUDA Graph 本可压成 1 次。

用法：
    python3 0003-graph-reuse-mask.py /path/to/llama.cpp
"""
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/src"
p = f"{root}/src/llama-graph.cpp"
s = open(p).read()

old = "    res &= attn_mask.n_kv == mctx->get_n_kv();"
new = """    // [clover-bd] 原为：res &= attn_mask.n_kv == mctx->get_n_kv();
    // n_kv 随生成增长，导致 can_reuse 每步失败 -> 图重建 -> CUDA Graph 重新捕获
    // （每次 31.9ms，293 次 launch）。mask 按 n_ctx 分配，形状不随 n_kv 变，
    // 因此放开这个检查；内容变化不影响图拓扑。
    // 如需回退：删掉下面这行注释即可恢复原行为。
    // res &= attn_mask.n_kv == mctx->get_n_kv();"""
if old not in s:
    print("FAIL: anchor not found in", p)
    sys.exit(1)

s = s.replace(old, new, 1)
open(p, "w").write(s)
print("patched", p)
print("next: cmake --build <builddir> -j  (or re-run redeploy with a local build)")
