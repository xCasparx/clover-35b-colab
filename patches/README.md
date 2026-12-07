# 上游补丁

## 0001-gdn-fp16-turing.patch

Turing（T4）上 GDN 的 fp16 支持，块前向 1.82×。已编入 `bin-t4-fp16` / `bin-t4-graphs`。

## 0002-cuda-graph-compute-timing.patch（诊断用，未应用）

**目的**：定位 BD 每次 `llama_decode` 的 26ms CPU 开销。

**背景**（阶段 5 实测）：
- GPU 每 token 只忙 3.5ms，墙钟 69ms → 利用率 6%
- `fwd` 与 token 数无关（block=1 是 38.0ms，block=2 是 37.6ms）→ 固定 CPU 开销
- 每次调用 293 次 kernel launch + 141 次 `cudaMemcpyAsync`
- `sched_reserve: max nodes = 37296`

**要回答的问题**：`cgraph->n_nodes` 实际是多少？
- 若约 37k → 26ms ÷ 37k ≈ 0.7μs/节点，问题是**节点太多**（要减算子）
- 若约 600 → 43μs/节点，问题是**单节点调度太慢**（要查调度器）

**用法**：

```bash
export GGML_CUDA_DEBUG_TIMING=1
export GGML_CUDA_DISABLE_GRAPHS=1     # 图本来就没生效，禁用省掉检查
/content/bd ... -n 64 --snapshot --block 2
```

每 50 次调用打印一次 `n_nodes` 与两段累计耗时。

**注意**：补丁里的 `...` 是省略的原文，应用时需要手工对齐上下文。
