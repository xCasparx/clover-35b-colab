# 明天要做的事（按优先级）

> 前置：开新 Colab 服务器后先跑 `python3 bench/redeploy.py`（约 8 分钟）。

---

## 任务 0：搞清「部分接受的状态回滚」（最高优先，见 docs/EXTERNAL.md）

**FastLLM 的做法**：保存初始 FP32 状态 + **逐 token 更新记录**，部分接受时
**按原有舍入顺序重建状态**（避免逐 token 保存完整矩阵）。

**我们的做法**：`restore()` 到块起点 → 重编已接受前缀。

**要验证**：重编路径和原始递推的数值是否一致。
- (a) 直接递推 N 个 token 的状态
- (b) 递推 M 个 → restore → 重编 N-M 个的状态

比较两者 L2。**若非零，说明舍入路径不同 -> 长输出累积漂移**（这正是我们看到的
「短输出连贯、长输出乱码」）。

---

## 任务 1：验证 coreset 的影响

### 为什么

`build_clover_coreset` 让**整块共享一个专家集合**（按块内聚合的路由质量，保留 top_p=0.9）。
没有它，块内每个位置各自路由到不同专家 —— 预测更难一致。

### 现状（bug）

```cpp
// llama-arch.cpp:266 定义了键名
{ LLM_KV_CLOVER_CORESET_ENABLED, "%s.moe_block_coreset_enabled" },
// 但 llama-model.cpp 里【从来没有】 get_key() 读它
```

`hparams.clover_coreset` 永远是默认 `false` → `build_clover_coreset()` 永远不执行。
该函数有 27 个算子 x 40 层 = 1080 节点，占整图 **21%**。

### 两种验证方式

**A. 最小改动（推荐先试）：强制启用**

`bench/build_coreset.py` 已经写好了：把 `clover-moe.cpp:571` 的条件从
`if (!cparams.causal_attn && hparams.clover_coreset)` 改成 `if (!cparams.causal_attn)`。

注意：**只有 preview 模式（非因果）才会走这条分支**，所以要配合 `--preview` 测。

**B. 正规修法：补上 loader 读取**

在 `llama-model.cpp` 的 clover_moe 加载段加：

```cpp
ml.get_key(LLM_KV_CLOVER_CORESET_ENABLED, hparams.clover_coreset, false);
ml.get_key(LLM_KV_CLOVER_CORESET_TOP_P,   hparams.clover_coreset_top_p, false);
```

但 GGUF 里没有这个键，所以还需要给 GGUF 补元数据（或用方式 A）。

### 编译注意（上次踩过的坑）

**必须指定 CUDA 架构，否则 cmake 会为所有架构编译，40+ 分钟都编不完：**

```bash
cmake -S /tmp/src -B /tmp/src/build-coreset \
  -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_CUDA_ARCHITECTURES=75    # ← T4 = sm_75
cmake --build /tmp/src/build-coreset -j4 --target llama
```

**不要用 `| tail`**（输出被缓冲，看不到进度）。直接看原始输出。

**编译中途服务器被回收过两次**，建议先确认配额充足再开始。

### 预期

- 若质量提升 → 大块（b8/b16）可能变得可用，配合 preview 的 56 tok/s 就是真正的突破
- 若质量不变 → coreset 只是性能开销（11% launch），可以永久跳过

---

## 任务 2：长输出退化 —— 已确认是模型性质（不用查了）

**OxBee 模型卡原文：**

> "Generaciones muy largas pueden volverse repetitivas; ... pero son
> **controles suaves y no garantizan ausencia de repetición**."

**模型卡自己承认长生成会重复，且不保证能避免。**
所以我们观测到的「400 token 干净、512 token 末行崩」是模型的固有性质。

**→ 这条任务关闭。** 剩下能做的只有：把输出限制在 ~400 token 以内，
或者在应用层做「检测到重复就重新生成/截断」。

### 原记录（保留）

## 任务 2（旧）：查长输出乱码的真因

### 现象

| 长度 | 配置 | 结果 |
| ---: | --- | --- |
| 192 | b16 preview | 连贯（`user provided a Python function definition`） |
| 256 | b16 preview | 崩（`1. **standand=**:2222222222222`） |
| 400 | b16 preview | 崩（`_qu_qu_qu_qu_qu`） |
| 192 | b8 preview | 局部重复 |
| 400 | b8 causal | 崩（`ticksicksicksick`） |

**短输出连贯、长输出乱码 → 状态在长序列上漂移。**

### 最可疑的点

**因果/非因果切换时 KV 的一致性。**

流程是：prefill（因果）→ 去噪（非因果）→ 刷新（因果）→ 下一个块。

- 去噪时，块内 mask 位置的 KV 是用**双向**注意力的隐状态算的
- 刷新时，同样位置的 KV 用**因果**隐状态重算
- 理论上刷新会覆盖，但**前缀位置的 KV 是 prefill 时（因果）算的**，
  去噪时以非因果方式读取 —— 是否等价？

### 具体查法

1. **对比"只在第 1 个块用 preview，之后全因果"** 与 "全程 preview"
   如果前者不崩 → 问题出在累积漂移；如果一样崩 → 问题出在单次切换

2. **对比"全程因果的 b8" 与 "全程 preview 的 b8" 在第 1 个块的输出**
   如果第 1 块就不同 → 是 attention mask 本身的问题

3. **加日志**：每个块结束后打印 GDN 递推状态的范数
   （`llama_state_seq_get_data_ext` 拿到 buffer 后算 L2）
   如果范数单调增长/爆炸 → 状态漂移确认

### 参考

官方 HF 文档明确要求：
> "completed blocks are **replayed causally** before their state is persisted."

所以刷新必须因果。要查的是「刷新之后，前缀 KV 和状态是否真的回到了干净状态」。


---

## 参考：外部实现的关键数据（详见 docs/EXTERNAL.md）

**CMF/Cortiq 0.8.52 把 Clover 的默认从块扩散改成了因果路径：**
RTX 5090 上 **120 tok/s（因果）vs 26 tok/s（去噪）**，差 4.6 倍。

**FastLLM 的默认配置：** 块宽 16、自投机、接受规则 `threshold`（ratio=1, delta=0.6）、
SM75 用 FP16、coreset 每请求独立保留。

**结论：连厂商生态里的高速实现都放弃块扩散了。**
如果目标只是「T4 上跑得最快」，优化 AR 路径可能比死磕 BD 划算 —— 需要拍板。
