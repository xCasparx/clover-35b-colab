# BD 优化 · 完整实验记录（压缩版）

> **⚠️ 存档**：本文是 **NanoPlus (2.9 bpw)** 阶段的实验索引（2026-12-05 ~ 12-09）。
> 多数结论已被 `SUMMARY.md` 第十五~二十节推翻（换 MiniPlus 3.41 bpw 后最优是 `--block 3`）。
> **当前结论以 `SUMMARY.md` / `README.md` 为准。**
>
> **完整叙述版**：`docs/archive/BD-STAGE4-full.md`（3132 行，含当时的推理过程）。
> 本文是它的压缩版：**保留全部数据与结论，删掉推理叙述。**

环境：Colab T4 15GB · Clover-35B-A3B NanoPlus 2.9bpw · llama.cpp `4838ffb` · `bin-t4-graphs`

---

## 一、总成绩

**2.19 → 23.9 tok/s（n=256，10.9×）；n=128 时 24.9（11.4×）。**

### 有效改动（按贡献）

| # | 改动 | 效果 | 怎么发现 |
| ---: | --- | ---: | --- |
| 1 | 崩溃修复（快照刷新时机） | 1.73× | 崩溃日志 |
| 2 | **块大小 32→2** | **+59%（相对 8）** | 扫参数（一开始漏了 2/4） |
| 3 | CPU logit 路径（哈希→直索引 + exp 截断） | +28% | 代码审查 |
| 4 | refresh 只重编本块（O(block) 而非 O(n)） | +22% | 代码审查 |
| 5 | 快照放显存（`ON_DEVICE`） | +20% | 重测旧结论 |
| 6 | 联合置信度提交（`--joint`） | +65% | 文献（SetCommit） |
| 7 | 部分状态回滚（`PARTIAL_ONLY` + `seq_rm`） | +5% | 扫参数 |
| 8 | out_ids 恒定 + 禁用 CUDA Graph | +14% | 图输入分析 |

### 累计进度

| 阶段 | tok/s | 相对 |
| --- | ---: | ---: |
| 原始（replay, 32 步, 全量回滚） | 2.19 | 1.00× |
| + snapshot 模式 | 2.57 | 1.17× |
| + 崩溃修复 | 2.97 | 1.36× |
| + 部分状态回滚 | 3.13 | 1.43× |
| + 阈值 0.80 | 3.74 | 1.71× |
| + block 8 | 6.70 | 3.06× |
| + CPU logit 优化 | 8.65 | 3.95× |
| + refresh O(block) | 10.41 | 4.75× |
| + ondevice 快照 | 12.22 | 5.58× |
| + block 2 | 19.06 | 8.70× |
| **+ out_ids 恒定 + 禁用 graph** | **23.9~24.9** | **10.9~11.4×** |

### 成本模型（最终版）

```
每 token = (步数/块 + 1 次 refresh) / 块大小 × 单次前向
fwd(N)     ≈ 25 + 7N   ms   （去噪，带 logits）
refresh(N) ≈ 25 + 6N   ms   （刷新，不带 logits）
AR         = fwd(1) = 33.2 ms/token
```

| 块 | 步/块 | 前向次数/token | 单次前向 | 实测 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 7.4 | 1.05 | 65 ms | 12.3 tok/s |
| 2 | 2.0 | 1.50 | 35 ms | **19.6 tok/s** |

**反直觉点**：block=2 的「前向次数/token」更高（1.5 vs 1.05），但每次前向便宜得多。
小块的胜利来自「单次前向便宜」，不是「步数少」。

---

## 二、阶段 4（2026-12-05）：2.19 → 10.6 tok/s

### 基线（block=32, 24 步/块）

| 指标 | 数值 |
| --- | --- |
| 每 token 前向次数 | 0.88 |
| 端到端 | **2.59 tok/s** |
| 每步延迟 | 495 ms（其中 ~295 ms 是快照回滚，60%） |

对比 `--replay`（每步重编前缀）：2.19 tok/s。

### 实验索引

| 假设 / 改动 | 结果 | 结论 |
| --- | --- | --- |
| 减少步数（32→8/6/4） | 2.57 / 6.85 / 9.09 / 13.91 tok/s | 速度线性提升，**质量全崩**（`ㅁㅁㅁㅁ`、`a a a a`） |
| 崩溃修复（clear→重编→snapshot） | 1.64 → 2.04 tok/s（1.73×） | 纯正确性修复 |
| 回滚成本 vs 上下文 | ctx 4096 vs 1024：2.97 vs 3.02 | **无关** —— 固定 25 次 cell 读回 |
| 阈值 0.95/0.80/0.60/0.40 | 2.27 / **3.74** / 3.17 / 3.35 | **0.80 是甜点**（1.65×，前 70 字与 0.95 完全一致） |
| 块大小 32/16/8/4 | 3.71 / 6.04 / **6.70** / 6.30 | 8 最优；4 因固定开销摊不薄而变慢 |
| 质量验收（512 token，b32 vs b8） | 2092 vs 2141 字 | 质量一致，**b8 快 1.58×** |
| O(accept) refresh（只重编已提交） | 12.20 tok/s | **输出 `ttttttt`** —— 回滚粒度对不上 GDN |
| S2D2 验证器改 O(block) | 0.71 → 5.73（K=6 b8）、10.57（K=4 b16）、7.14（K=6 b32） | 速度解决，**质量全崩**（`keeper keeper`） |
| Qwen3-0.6B 推测解码 | 基线 38.02；draft8 16.61；draft16 25.72 | **比 AR 还慢** —— 接受率 <33% |
| SetCommit 联合提交（joint 0.50/0.30） | 5.01 / 6.10 tok/s | 0.30 崩（`bottle bottle`）；论文的 1.7× 没复现 |
| 编译选项 -O2 / -O3 / +ffast-math | 8.59 / 8.51 / 8.73 | ffast-math 把 cpu-logit 砍 45%，端到端只 +1.6% |
| 快照放显存（ondevice） | restore 18.9 → **1.2 ms**；10.21 → 12.21 | **+20%**（早期测错：当时回滚只占 11%，被噪声掩盖） |
| 日志解读修正（logits 不是瓶颈） | logit_k 8/4/2/1 → 14.64/14.88/17.16/17.81 | 每个 logit 约 0.7ms，不是 7ms |
| Early Exit | 32 块中 0 块撞上限 | ✅ 已实现，有效 |
| Adaptive Step（block=8） | 与基线逐字相同 | ❌ 无对象可调（0/32 撞上限） |
| Adaptive Step（block=16） | 8/16 块撞上限（50%） | 有意义但 b16 本身慢 26% |
| 块大小 8/16/32/64 | 13.00 / 9.57 / 5.78 / **OOM** | 8 最优；64 因 `n_rs_seq` 分配 4GB 而 OOM |
| `n_rs_seq = 1` | 13.00 → **2.60 tok/s** | ❌ state save/restore 静默失败，退回 replay |
| 跨块流水（`--commit-at`，保守） | 13.25 vs 基线 13.36 | ❌ 无收益（省一个便宜前向，又加回一个） |
| 跨块流水（激进，5 步） | **22.26 tok/s** | ❌ 崩（`years years years`） |
| **块大小扫到 2** | **19.02 tok/s**（b4 15.85、b8 12.30、b16 9.97） | **突破** —— 步/token 从 0.88 降到 0.50 |
| block=2 joint 0.50/0.30/0.15 | 19.23 / 19.04 / 19.38 | 几乎无影响（p50 恒为 2 步），保留 0.50 |
| block=2 joint 0.10/0.01/0.001 | 20.42 / 22.11 / **24.64（崩）** | 0.10 可接受（+4%），0.001 质量崩 |
| 长文本 1536 token | 18.94 tok/s，6144 字，多样性 1.000 | ✅ 无退化（比 512 只慢 3%） |
| 编程（merge_intervals / FizzBuzz） | 21.90 / 20.00 tok/s | ✅ 结构完整可运行（代码比故事快：token 更可预测） |
| 全文 5 段检查 | 全 1.000 | ✅ 中段无崩溃 |
| `--floor` 单点置信度保护 0/0.30/0.45 | 25.15 / 25.21 / 24.80，输出逐字相同 | ❌ 重复的置信度 **>0.45**，任何阈值都拦不住 |
| 稳定性：位置断言 + `--rep-guard` | 语法通过，未上 GPU 验证 | 位置断言零开销；rep-guard 默认关 |

### 阶段 4 的三次「假结果」（记录以免重走）

| 假结果 | 真相 |
| --- | --- |
| 24.97 tok/s（block=2） | `commit_at` 默认 = cap-1 → 第 1 步就强制填满，丢掉最后一步 logits；输出循环 |
| 25.18 tok/s + 多样性 0.371 | 用了**旧二进制** `/content/bds`（没传 `--commit-at`） |
| 编程「输出为空」 | prompt 里的反引号被 shell 当命令替换，prompt 被截断 |

**指标 bug**：旧的「最长连续 4-gram / 总数」抓不到周期循环
（`name name lighthouse name name lighthouse` 被判成 0.003）。改成**4-gram 多样性**（去重数/总数）。

---

## 三、阶段 5（2026-12-07）：GPU 只占 6%

### 决定性测量

```
nsys decode-only：total GPU 222.1 ms / 3.8 s 墙钟 → GPU 利用率 6%
GPU 每 token 只忙 3.5 ms（≈ 1.1GB 专家权重 ÷ 320GB/s 的理论值）
```

### 三个推论，全部验证

| 推论 | 证据 |
| --- | --- |
| fwd 与 token 数无关 | block=1: 38.0 ms；block=2: 37.6 ms |
| CUDA Graph 有害 | 禁用 24.47 tok/s vs 启用 23.82 |
| 根因是 `out_ids` 每步变 | `llama_graph_n_input_tensors: 'out_ids' [32] is used by node 'node_4981'` |

**`out_ids` = 「哪些位置要算 logits」**。BD 每步改 `pending` → `out_ids` 变 → 37k 节点的图每步重捕获。

### 修复与效果

每步请求**所有**位置的 logits（多算一个只值 0.7ms），再禁用 graph：

| 配置 | fwd | tok/s |
| --- | ---: | ---: |
| 修复前 | 37.0 | 19.06 |
| **out_ids 恒定** | 28.3 | 21.74 |
| **+ 禁用 graph** | — | **24.2~24.9** |

### 时间归属（修正两次计时错误后）

```
fwd 33.8 = submit 31.9（llama_decode 的 CPU 时间，94%）+ gpu-wait 1.9（6%）
31.9 ms ÷ 293 次 launch = 109 μs/次（正常 cudaLaunchKernel 是 2~5μs）
```

**两次计时都错在「加在了错误的函数上」，错误结果看起来完全合理。
自检方法：拆分后各项之和必须等于总时间。**

### 真正的根因：mask 宽度 = n_kv

```cpp
// src/llama-graph.cpp:33
const auto n_kv = mctx->get_n_kv();                            // 每步增长
ggml_new_tensor_4d(ctx, type, n_kv, n_tokens, 1, n_stream);    // mask 宽度 = n_kv
```

| 后果 | 说明 |
| --- | --- |
| 图的形状每步变 | mask 是图里的张量，宽度变 → 图变 |
| CUDA Graph 无法跨步复用 | 形状不同 → 必须重捕获 |
| 每次捕获 + 5720 次 launch | = 31.9 ms/次 |

**A 方案（mask 固定 n_ctx）不可行**：

```cpp
// ggml/src/ggml-cuda/fattn.cu:149
mask->ne[0] == K->ne[1] && ...   // flash attention 硬性要求 mask 宽度 == K 长度
```

K 是 KV cache 的视图，长度 = n_kv。要让两者都固定，就得让 K 也按 n_ctx 取视图 →
attention 扫 4096 列（2 个 query 时 64× 开销），且未初始化内存里的 NaN 会污染输出。

**B 方案（mask 按桶对齐）同样不可行** —— 只改 mask，K 没跟着变。

**结论：CUDA Graph 复用被「mask/K 宽度跟随 n_kv」这个设计挡住，不是调参能解决的。**

### 试过无效

| 尝试 | 结果 |
| --- | --- |
| `-ub 8` | fwd 29.6 vs 默认 28.8，无差异 |
| `-ot token_embd.weight=CUDA0` | 略慢（23.71 vs 24.93） |
| `n_ubatch = block` | **静默失败**（跑完无任何 `[bd]` 输出） |
| `FORCE_MMQ=1` | 无差异 |
| `GGML_CUDA_GRAPH_OPT=1` | n_reused=35 不变 |
| `-c 512` vs 4096 | submit 都是 34ms，无关 |
| few-row 内核 | Turing（7.5）上被禁用（依赖 Ampere MMA） |

### 一个被撤回的结论

一度认为「82 次图分割 = 26ms 的来源」——**撤回**。`sched_reserve` 打印的 82 是为
n_tokens=256 预留的数字，不是运行时的；两个本该改变它的开关实测都没改变。

---

## 四、阶段 6（2026-12-08）：kernel 清单

### 5720 次/步（此前算的 293 是除错了 —— 该除以步数，不是 token 数）

| 次数/步 | 占比 | avg μs | kernel |
| ---: | ---: | ---: | --- |
| 689.4 | 12% | 2.2 | `quantize_q8_1`（MMVQ 的激活量化） |
| 559.7 | 10% | 2.2 | `cpy_scalar_contiguous<float, bf16>` |
| 512.7 | 9% | 2.2 | `cpy_scalar_contiguous<bf16, float>` |
| 432.0 | 7.6% | 16.0 | `mul_mat_vec_q`（真正的矩阵乘） |
| 284.7 | 5% | 2.7 | `k_bin_bcast<add>`（残差） |
| 265.8 | 4.6% | 2.7 | `reduce_rows_f32` |
| 247.8 | 4.3% | 2.8 | `cpy_scalar<bf16, float>` |
| 208.8 | 3.7% | 2.3 | `k_bin_bcast<mul>` |
| 189.9 | 3.3% | 2.3 | `k_bin_bcast<sub>` |
| 176.4 | 3.1% | 2.4 | `unary_gated_op<ggml_silu>` |
| 153.7 | 2.7% | 3.7 | `mul_mat_vec_f` |
| 136.5 | 2.4% | 3.0 | `k_get_rows_float` |
| 132.9 | 2.3% | 1.7 | `unary_op<ggml_sigmoid>` / `k_set_rows<float>` |
| 114.8 | 2% | 1.7 | `scale_f32` / `unary_op<ggml_sqrt>` |
| 75.9 | 1.3% | 1.9~4.2 | `moe_weighted_reduction` / `soft_max_f32` / `clamp_f32` |
| 64.8 | 1.1% | 8.0 | `mul_mat_vec_q_moe` |
| 57.0 | 1% | 2.7 | `concat_non_cont` |

### 按类别

| 类别 | 次/步 | 占比 |
| --- | ---: | ---: |
| **dtype 转换（cpy）** | **1320** | **23%** |
| 逐元素（bin_bcast + unary + scale + clamp） | 1222 | 21% |
| 量化（quantize_q8_1） | 689 | 12% |
| 真正的矩阵乘 | 777 | 14% |
| 归约 / softmax / 路由 | 700 | 12% |
| get_rows / set_rows / concat | 326 | 6% |

**44% 的 launch 是微小的逐元素运算（1.7~2.8 μs），矩阵乘只占 14%。**

### CPY 直方图（决定性数据）

| 目标 | 次数 | 占比 |
| --- | ---: | ---: |
| ffnn_moe_out | 720 | 12.6% |
| attn_residual | 720 | 12.6% |
| _out | 702 | 12.3% |
| attn_out | 540 | 9.5% |
| ffnn_out | 360 | 6.3% |
| **残差流小计** | **3042** | **53%** |
| conv_output_silu | 270 | 4.7% |
| attn_pregate | 180 | 3.2% |
| **卷积历史窗口 cache_r_10/11** | **90** | **1.6%** |

**根因：残差流的 dtype 不匹配。** MoE / attention 的输出类型 ≠ 残差流类型，
llama.cpp 在 `cur = cur + ffnn_out` 处插 cast，每层 2 次 × 40 层。

**修法**：让 `mul_mat_id` / attention 的输出直接是残差流类型。**上限约 13% 的 launch 减少。**

### 试过无效

| 尝试 | 结果 |
| --- | --- |
| `--rs-seq 0`（去掉卷积窗口循环搬移） | **5.54 tok/s（慢 4.4×）** —— state save/restore 失效 |
| 环形缓冲区重写 GDN 状态 | 只值 **1.6%**（卷积窗口仅 90/5700）—— 不做 |

**真正的大头是 `ssm-conv.cu` / `gated_delta_net.cu` 全是 F32-only，
而激活是 bf16 → 每个 GDN 子操作边界都要转两次。**
修法是把 GDN 内核模板化到 bf16（`ssm-conv.cu` 207 行 + `gated_delta_net.cu` 539 行）。

---

## 五、阶段 7（2026-12-09）：六条独立证据

| # | 证据 | 数据 |
| ---: | --- | --- |
| 1 | 增量解码是对的（coreset 假设被推翻） | block=2 快照 24.38 vs 全量 5.71，**质量都 1.000** |
| 2 | 大块退化与实现无关 | block=8 **全量**（官方做法）也退化（0.370） |
| 3 | 重复惩罚无效 | rep-pen 0.9/2.0/3.0 → 38.55/**39.41**/33.20，输出 `perhaps perhaps` |
| 4 | 温度采样更差 | temp=0.7 → 多样性 0.000（temp=0 时 1.000） |
| 5 | 官方调度只保住 1 token/步 | b4s4 19.83(1.000)、b8s8 24.27(1.000)、b4s2 30.02(0.416)、b8s4 33.90(0.118) |
| 6 | 文献 | LLaDA-2.0-mini/GSM8K：4 token/步 83.09 → 8 token/步 49.81 |

### 源码里的三个事实

1. **`width = ubatch.n_seq_tokens`**（`clover-moe.cpp:149`）——
   `history_bias = b + c·log(width/32)`，**随批内 token 数变化**（32 是训练参考值）。
2. **官方实现默认「全序列解码 + 128 步」**（`common.h:416`）—— O(n²) 的质量参考，不追求速度。
3. **官方参数有 `alg_temp` / `add_gumbel_noise`**。

### 结论

| | forward/token | 每次前向的 token 数 |
| --- | ---: | ---: |
| AR | 1 | 1 |
| BD（1 token/步，质量可保） | ≈1 | **N ≥ 2（更贵）** |
| BD（N token/步，速度够） | <1 | N，但**质量崩** |

**要赢 AR 必须「一次前向定稿 ≥2 个 token」，而这正是所有证据都证明会崩的操作。**

---

## 六、阶段 9~13：2 token/步、推导、不等式

### 阶段 9：2 个安全，3 个就崩

| block | steps | 每步提交 | tok/s | 尾部 | |
| ---: | ---: | ---: | ---: | --- | --- |
| 2 | 阈值 | ~1 | 21.90 | `a constant, hollow note played through the stone throat` | ✓ |
| **2** | **1** | **2** | **27.66~28.23** | `angry, white-capped fury when storms gusted` | **✓** |
| 3 | 1 | 3 | 33.83 | `keeper keeper keeper keeper` | ✗ |
| 4 | 1 | 4 | 40.22 | `A remote isolated isolated isolated2222` | ✗ |

**512 token 长测暴露代价**：

| 配置 | tok/s | 词数 | 尾部 |
| --- | ---: | ---: | --- |
| 阈值（~1/步） | 20.77 | 403 | `he guided the little boat clear the reef` ✓ |
| steps=1（2/步） | **27.58** | 309 | `No spoke until spoke dawn down` ✗ 语法散 |

**steps=1 是「快 33%、语法受损」，不是免费提速。**

### 阶段 10：为什么赢不了（推导）

```
BD = 1 次去噪前向（产 N token）+ 1 次刷新前向（修状态）= 每块 2 次前向
吞吐 = N / 2(25 + 7N)
     → N=2: 25.6（实测 27.4）
     → N→∞: 71
```

**块越大越快，但 N≥3 时 token 互相看不见（位置 p+1 看到的是 p 的 mask 嵌入）。**

### 阶段 11：流水线 71~84 tok/s，但输出垃圾

| 配置 | tok/s | 输出 |
| --- | ---: | --- |
| b2s1 基线（有 refresh） | 27.44 | `angry, white-capped fury...` OK |
| b2s1 pipeline（无 refresh） | **71.34** | 连续双引号重复 崩 |
| b3s1 pipeline | **84.36** | `The point: 11 -'s title " " Keeper?TheTheThe` 崩 |

**refresh 不只是修 KV，它还推进 GDN 递推状态（30/40 层是线性 SSM）。**
不 refresh，状态累积 mask 痕迹，几块后只会输出引号。**这是 2.6 倍的价格。**

### 阶段 12：T4 是 launch-bound，不是模型

| 平台 | 每 token launch | 结果 |
| --- | ---: | --- |
| **T4（我们）** | AR 5720；BD 11440 | **BD 慢 1.4 倍** |
| **5070 Ti（官方）** | launch 更便宜，GPU 快 5~10 倍 | **BD 快 2.1 倍** |

**5720 × 4.5μs ≈ 26ms —— 正好等于 AR 每 token 的耗时。**

**大块测试（训练分布是 32）**：b16/24/32 一次定稿 → 91.53 / 92.94 / 90.68 tok/s，全是 `keeper keeper`。
**即使在训练分布内，一次定稿 16~32 个也退化 —— 模型的并行能力远小于块大小。**

### 阶段 13：不等式

```
BD(N) = (fwd(N) + refresh(N)) / N = (50 + 13N) / N
要赢 AR： (50+13N)/N < 33.2  →  N > 2.48  →  N ≥ 3
```

| N | 理论 tok/s | 实测尾部 | 质量 |
| ---: | ---: | --- | --- |
| 2 | 25.6 | `angry, white-capped fury` | 1.000 OK |
| 3 | 33.7 | `keeper keeper keeper keeper` | 0.780 崩 |
| 4 | 39.2（= AR） | `A remote isolated isolated isolated2222` | 0.416 崩 |
| 8 | 52.0 | `keeper keeper keeper` | 0.118 崩 |

**交点和质量崩溃点重合 —— 这就是全部问题。**

**关键补充：是「块里有几个 mask」决定质量，不是「每步提交几个」。**

| 配置 | mask 数 | 每步提交 | 质量 |
| --- | ---: | ---: | --- |
| block=2 steps=1 | 2 | 2 | **1.000** |
| block=4 steps=2 | 4 | 2 | 0.416 |
| block=8 steps=4 | 8 | 2 | 0.113 |

---

## 七、阶段 14~16：外部对照与最后的 bug

### 阶段 14：SGLang PR #46927 —— 自投机，也不适用

> Clover generates a block of draft tokens through its **preview pathway**,
> verifies through the **autoregressive pathway**, and commits the accepted prefix.

| 场景 | 配置 | tok/s | 质量 |
| --- | --- | ---: | --- |
| 创意写作 | b4 s2d2（6 步草稿） | 16.79 | **1.000** ✓ |
| 创意写作 | b8 s2d2 ds1 | 39.21 | 0.138 崩 |
| 数学 | b2s1 基线 | **28.64** | **1.000** ✓ |
| 数学 | b8 s2d2（5 步草稿） | 16.18 | **1.000** ✓ |

**两个发现**：
1. **质量是任务相关的** —— 同样 b8+s2d2，创意写作退化，数学题 1.000。
   这个模型在结构化任务（数学/Agent）上的并行能力明显强于创意写作。
2. **验证器不改变草稿器的提交速度**，只负责校验。b8 要 5 步草稿 → 6 次前向/8 token。

**SGLang 在 H200 上 450 tok/s 的三个原因**：launch 开销低 + **用 CUDA Graph**（我们被 mask 宽度挡住）
+ 96.6% 是 MATH500。

### 阶段 15：对照官方 HF 实现 —— 我的实现是对的

| 参数 | 官方 | 我的实现 |
| --- | --- | --- |
| `block_size` | 32 | 2（可调） |
| `threshold` | 0.95 | 0.95（`--floor`） |
| `mask_token_id` | 151669 | 151669 |
| `algorithm` | `low_confidence` | 阈值模式 |
| `logits_alignment` | `same_position` | 同位置（无 shift） |
| `gdn_reference_block_size` | 32.0 | `log(width/32)` |
| `attention_pattern` | `causal_prefix_bidirectional_block` | llama.cpp 默认 |
| `moe_block_coreset_top_p` | 0.9 | 同 |

**核心参数完全一致。官方的生成循环第 4 步「因果重放提交缓存」就是我们的 refresh。**

**连官方默认配置（block=32, threshold=0.95）在 T4 上也退化**：

| 提示 | tok/s | p50 | 输出 |
| --- | ---: | ---: | --- |
| 创意写作 | 61.10 | 2 | `keeper keeper keeper` |
| 写代码 | 71.31 | 2 | `quick quick quick quickort` |

**为什么阈值拦不住**：`p50=2` → 一步提交 16 个；重复 token 的置信度 **>0.99**，
任何阈值都放行。**退化不是阈值问题，是「模型陷入重复后过度自信」。**

**b8 的 37 tok/s 只能撑短输出**：192 token 基本可用；400 token 崩成 `1, to to to to ticksort_arr`。

**`--rep-throttle` 失败原因**：重复出现在输出末尾，那时这块早已提交完毕。
**根本矛盾：重复是「一步提交多个」的结果，而检测只能在提交之后做。**

### 阶段 16：预览路径从未启用（本阶段最重要的 bug）

```cpp
// src/llama-context.cpp:319
cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
```

`bd.cpp` 从没设 `attention_type` → 默认 CAUSAL → **块内双向从未生效**。

**证据**：`--causal` 与默认输出完全相同（24.54 vs 24.15）。

**修复：按调用切换**（prefill 因果 / 去噪非因果 / 刷新校验因果），用 `llama_set_causal_attn()`。
**不能整个 context 设 NON_CAUSAL**（会把 prefill 也变双向 → b2 preview 变成 p50=7、多样性 0.000）。

| 配置 | tok/s | 相对 AR(39) | 输出（192 token） |
| --- | ---: | ---: | --- |
| b2 preview | 16.39 | 0.42x | 连贯 |
| b8 preview | 29.51 | 0.76x | 局部重复 |
| **b16 preview** | **56.35** | **1.44x** | **连贯** |
| b32 preview | 55.82 | 1.43x | 崩 |

**首次超过 AR（56.35 vs 39），但只在 <200 token 上可靠**：400 token 崩成 `_qu_qu_qu_qu`。

---

## 八、失败清单（不要再试）

| 方向 | 结论 |
| --- | --- |
| 减少步数上限（8/6/4） | 提速 1.4~2×，输出全崩 |
| 专家数 2/4 | 只快 15%/20%，质量下降 |
| KV 类型 q4/q8/f16、FA on/off | 全在噪声内（178~198 ms） |
| MMQ / cuBLAS / FORCE_MMQ | 完全一样（186 ms） |
| CUDA Graph | 结构上不可能（mask 宽度跟随 n_kv） |
| 算子融合 / dtype | 上限 13%，不改前向数 |
| S2D2 | 提速但输出重复（验证器抓不到自我强化的重复） |
| Qwen3-0.6B 推测解码 | 38.0 → 16.6（反而慢） |
| logit 数量 1~8 | 8→1 只省 5 ms |
| `--floor` 单点置信度 | 到 0.45 都拦不住（重复是高置信度的） |
| `--adaptive` 难块加步 | block=8 时 0/32 撞上限，无对象可调 |
| `--commit-at` | 对 block=2 有害（丢最后一步 logits） |
| 跨块流水（合并 refresh） | 快照必须在 mask 写入前，拿不到 → 结构性死结 |
| 环形缓冲区重写 GDN | 只值 1.6% |
| `--rs-seq 0` | 慢 4.4×（state 机制失效） |
| `n_ubatch = block` | 静默失败 |
| 温度采样 | 把重复换成噪声 |
| 重复惩罚 | 2.0 能到 39.4 tok/s 但输出是坏的 |

**试过的全部组合**：块 1/2/4/8/16/32/64 · 步数 1/2/3/4/6/8/24/32 · 阈值 0.4/0.6/0.8/0.95 ·
joint 0.001/0.01/0.10/0.15/0.3/0.5/0.9/0.99 · 专家 2/4/8 · KV q4/q8/f16 · FA on/off ·
MMQ/cuBLAS/force · Graph on/off · 部分/全量回滚 · S2D2 K=4/6 · Qwen3-0.6B · SetCommit。

---

## 九、教训

1. **先量再改。** 两次代码审查各挖出一个 30% 级别的隐藏成本（CPU logit 28%、refresh 33%），
   两个都不在任何计时里，藏了几小时。
2. **「已经量过的部分」不等于「量对了」。** refresh 不在 `t_fwd` 里；cpu-logit 不在任何计时里。
3. **跨会话数字不可比。** 同一份代码的 fwd 在两次会话是 88.1ms 和 64.3ms（差 27%），
   T4 时钟随温度浮动。**所有 A/B 必须同会话内交替跑。**
4. **旧结论要重测。** `--ondevice` 早期测过「更慢」被搁置，后来重测发现快 20%
   —— 当时它占比小、被噪声掩盖。
5. **扫描参数时边界值要试到底。** 测了 8/16/32 就下结论「8 最优」，却没试 2/4 —— 最优点就在那里。
6. **用单一配置的测量去推「上限」，容易把配置的局限当成模型的局限。**
   「14.6 tok/s 是上限」只对 block=8 成立；block=2 用 1.5 次前向达到了 19.6。
7. **指标错了比没指标更危险** —— 它给你虚假的安全感。
   「最长连续 4-gram」抓不到周期循环；必须看尾部文本。
8. **「更快」的结果要先用质量指标验一遍再高兴。** 24.97 tok/s 那个是假的。
9. **测试脚本里用了哪个二进制，必须确认它是最新的。** 这一轮踩过两次。
10. **计时器本身也会出错。** 拆分后各项之和必须等于总时间（这次 `52.8 > 32.8` 本该一眼看出）。
11. **`2>&1 | grep` 会把错误也过滤掉。** 调试时先看不带管道的原始输出。
12. **跳过一个步骤时，必须逐项检查它原本负责的所有副作用。**
    跳过 refresh 时忘了 `snapshot()` → 2.99 tok/s + 输出错乱，不崩、不报错。
13. **环境备忘**：Colab 上源码在 `/tmp/src`（`4838ffb`），本机 `llamasrc/` 是**不同版本**
    （这次栽在这上面，基于本机版的分析全部作废）。
