# 上游补丁

## 0001-gdn-fp16-turing.patch

Turing（T4）上 GDN 的 fp16 支持，块前向 1.82×。已编入 `bin-t4-fp16` / `bin-t4-graphs`。

## 0002-cuda-graph-compute-timing.patch（诊断用，未应用）

打印 `cgraph->n_nodes` 与 `graph-check` / `node-loop` 两段耗时。
补丁里的 `...` 是省略的原文，应用时需手工对齐上下文。

## 已删除：0003-graph-reuse-mask

曾想通过放开 attn mask 的 `n_kv` 检查来让 CUDA Graph 复用。
**已证明不可行，代码已删，结论保留在 `docs/BD-STAGE4.md`：**

1. `fattn.cu:149` 硬性要求 `mask->ne[0] == K->ne[1]`
2. K 是 KV cache 的视图，长度 = `n_kv`（每步增长）
3. 所以 mask 宽度**无法**独立固定 —— A（固定 n_ctx）和 B（桶对齐）都被这一条挡住

**教训**：写补丁前先确认目标版本。我当时读的是本机 `llamasrc/`（较新），
而 Colab 上跑的是 `4838ffb`（较旧，函数名不同），锚点自然对不上。
