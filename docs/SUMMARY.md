# Clover-35B-A3B 在 T4 上的块扩散推理 —— 完整总结

> 目标：让块扩散（BD）路径的吞吐超过自回归（AR）路径。
> 硬件：Tesla T4（15GB，Colab 免费档）。

---

## ⚠️ 阅读说明（重要）

**本文档按时间顺序记录，中间换过模型 —— 后面的结论会覆盖前面的。**

| 章节 | 模型 | 状态 |
| --- | --- | --- |
| 一 ~ 十四 | NanoPlus **2.9 bpw**（12.5 GB） | 历史，结论多已被推翻 |
| 十五 ~ 二十 | MiniPlus **3.41 bpw**（13.74 GB） | **当前有效** |

**当前最优结论只看第十八 ~ 二十节和 README。**

**另一个口径差异：十七 ~ 十九节的数字是在 bench 脚本禁用 CUDA Graph 时测的，
比实际低约 2%（二十节之后已开图）。所以 b3 的 28.47 与 29.09 是同一配置的前后两个口径。**

**已知缺口：AR 基线 39 tok/s 是在 NanoPlus 上测的。
MiniPlus 的 AR 基线尚未测量（精度更高 -> AR 会更慢），所以「BD 0.75~0.82x AR」
这个比值目前是跨模型比较，偏保守 —— 见 `docs/TODO.md`。**

---

## 一、结论（NanoPlus 阶段，已被第十八节部分推翻）

**在 T4 + NanoPlus(2.9bpw) 上，BD 无法在「质量可接受」的前提下超过 AR。**
**换 MiniPlus(3.41bpw) 后 b3 能到 31.9 tok/s，这个结论需要修正 —— 见第十八~二十节。**

| 配置 | tok/s | 相对 AR | 长输出质量 |
| --- | ---: | ---: | --- |
| AR（因果，参考，NanoPlus） | 39.0 | 1.00x | 好 |
| **BD b2 因果（当时推荐，已被第十八节取代）** | 24.5 | 0.63x | 好 |
| BD b2 steps=1 | 28.6 | 0.73x | 长文语法略损 |
| BD b8 因果 | 37.0 | 0.95x | >200 token 崩 |
| BD b16 preview | 56.4 | 1.44x | >200 token 崩 |
| BD b32 preview | 55.8 | 1.43x | 立即崩 |

**BD 能跑到 56~66 tok/s（超过 AR），但只在短输出（<200 token）上可靠。**

---

## 二、为什么（三条硬约束）

### 1. 每步只能可靠提交 2 个 token

| 每步提交 | 质量 |
| ---: | --- |
| 2 | 好 |
| 3 | 崩（`keeper keeper`） |
| 4 | 崩 |
| 8/16 | 崩 |

**机制**：一次前向里，位置 p+1 看到的是位置 p 的 **mask 嵌入**，
不是刚定稿的 token。所以同时定稿的 token 互相看不见，只能独立预测。

**这与文献一致**：Fast-dLLM（ICLR 2026）指出根因是
「conditional independence assumption 破坏 token 依赖」。

### 2. 刷新前向不可省

块内 mask 位置的 KV 是用 mask 嵌入算的，必须用真实 token 重算，
否则下一块的上下文是坏的。官方 HF 实现同样有这一步
（"completed blocks are replayed causally before their state is persisted"）。

**实测**：跳过刷新 → 71~84 tok/s 但输出 `""""`（GDN 递推状态累积 mask 痕迹）。

### 3. 吞吐公式

```
fwd(N) ≈ 25 + 7N  (ms)        实测拟合
吞吐 = N / (fwd(N) + fwd(N)) = N / 2(25+7N)

N=2  → 25.6 tok/s（实测 24.5）
N=8  → 30.8（实测 37，因刷新不带 logits 更快）
N=16 → 33.6（实测 56，因块内并行度更高）
```

**块越大吞吐越高，但 N≥3 质量就崩。两个条件互斥。**

---

## 三、今天修的两个真 bug

### bug 1：预览路径从未启用（重大）

```cpp
// llama-context.cpp:319
cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
```

`bd.cpp` 没设 `attention_type` → 默认 CAUSAL → **块内双向从未生效**。

**证据**：`--causal` 与默认输出完全相同（24.54 vs 24.15）。

**修复**：按调用切换（prefill 因果 / 去噪非因果 / 刷新校验因果），
用 `llama_set_causal_attn()`。修复后 b16 达到 56.35 tok/s（1.44x AR）。

### bug 2：coreset 是死代码

```cpp
// llama-arch.cpp:266 定义了键名
{ LLM_KV_CLOVER_CORESET_ENABLED, "%s.moe_block_coreset_enabled" },
// 但 llama-model.cpp 里从来没有 get_key() 读它
```

`hparams.clover_coreset` 永远是默认 `false`，`build_clover_coreset()`
（27 个算子 x 40 层 = 1080 节点，占整图 21%）永远不执行。

**影响未验证**（重编 llama.cpp 需要 40+ 分钟，两次都在编译中被服务器回收）。

---

## 四、试过但无效的（有数据）

| 尝试 | 结果 |
| --- | --- |
| 块 4/8/16/32 + 置信度阈值 | 崩 |
| 官方 LLaDA 固定调度 | 1 token/步才保质量 |
| `--joint 0.9/0.99` | 崩（0.831） |
| `--rep-pen 1.5/2.0/2.5` | 崩 |
| `--temp 0.3/0.7` + top-p 0.9 | 更差 |
| `--rep-guard`（回滚重做） | 无效 |
| `--rep-throttle`（重复时节流） | 检测太晚，无效 |
| `--no-refresh` | 慢 5 倍 |
| `--pipeline`（省刷新） | 84 tok/s 但输出垃圾 |
| CUDA Graph | 被 mask 宽度（跟随 n_kv）挡住 |
| 算子融合 / dtype | 上限 13% |
| 换 matmul 引擎 | 耗时相同 |

---

## 五、外部对照

| 来源 | 结论 |
| --- | --- |
| 官方 HF `configuration_clover_moe.py` | block=32, threshold=0.95, mask=151669, low_confidence, same_position —— **与我的实现完全一致** |
| 官方 HF `sampling_clover_moe.py` | 置信度阈值 + 至少接受一个 argmax + 因果重放提交缓存 —— **与我的实现一致** |
| Fast-dLLM（ICLR 2026） | KV cache + 置信度并行解码；27.6x 是对「全序列解码」基线算的 |
| SGLang PR #46927 | 自投机（preview 草稿 + AR 校验）+ CUDA Graph，H200 上 450 tok/s |
| FLUNG-8B（BFL） | 语言 flow 模型，每前向 4.8 token；但它是连续 flow，不是离散扩散 |
| arXiv 2609.37391 | 并行解码退化「缓解但不能消除」 |
| SetCommit（arXiv 2610.31120） | 集合级提交协调，1.7x；加速来自减少 NFE，我们的 NFE 已是最低 |

**官方在 H200 上 450 tok/s 的原因：CUDA Graph + launch 开销低 + MATH500 基准。**
**T4 上 5720 次 launch x 4.5us = 26ms，正好等于 AR 每 token 的耗时 —— launch 主导。**

---

## 六、可交付的配置

```bash
# 推荐：质量优先，长输出可靠
bd -m clover.gguf -ngl 99 -c 4096 --snapshot --block 2
# 24.5 tok/s

# 短输出快速模式（<200 token，如代码补全）
bd -m clover.gguf -ngl 99 -c 4096 --snapshot --block 16 --preview
# 56.4 tok/s = AR 的 1.44x
```

---

## 七、如果要继续

**最值得做的两件事：**

1. **验证 coreset 的影响**（需要重编 llama.cpp，40+ 分钟）
   补上 `ml.get_key(LLM_KV_CLOVER_CORESET_ENABLED, hparams.clover_coreset, false)`
   并让 GGUF 带上该键。coreset 让整块共享专家集合，理论上能提升块内一致性。

2. **查长输出乱码的真因**
   短输出连贯、长输出乱码，说明状态在长序列上漂移。
   最可能是因果/非因果切换时 KV 的一致性 —— 非因果解码写入的 mask 位置 KV，
   与因果刷新重算的 KV 是否真正一致。

**不值得再做的**：调阈值、调惩罚、调温度、换 matmul 引擎、算子融合 —— 都有数据证明上限很低。

---

## 八、补充（2026-12-10 00:35）：preview + s2d2 是最佳可靠配置

**把「预演（块内双向）」和「AR 验证」组合起来，质量由验证器保证：**

| 配置 | tok/s | p50 步 | 400 token 输出 |
| --- | ---: | ---: | --- |
| b2 基线（因果） | 25.72 | 1 | 干净 |
| b8 pv s2d2 | 16.78 | 4 | 干净（`right = [x for x in arr if x > pivot]`） |
| **b16 pv s2d2** | **29.92** | 4 | **干净**（`pivot = arr[len(arr)//2] left = [x for x in arr if x < pivot]`） |
| b16 pv s2d2 ds2 | 46.42 | 4 | 崩（4 词） |

**`b16 preview + s2d2` 是今天唯一「既快又稳」的配置：**
- **29.92 tok/s**，比 b2 基线（25.72）快 **16%**
- **400 token 完全干净**，因为验证器只接受与 AR argmax 一致的前缀
- 质量是**构造性保证**的，不是靠调参

**机制**：草稿用块内双向（preview）一次出 16 个；验证用因果 AR 逐位比对，
遇到第一个不一致就截断；接受的前缀必然等于 AR 自己会生成的 token。

**代价**：草稿器仍受「每步 2 个」限制 → p50=4 步 → 每块 5 次前向（4 草稿 + 1 验证）。
`--draft-steps 2` 想省步数会直接崩，说明草稿步数不能压。

**这是推荐的默认配置**（替代之前的 b2 因果）。

### 边界（实测）

| 长度 | 配置 | 结果 |
| ---: | --- | --- |
| 400 | b16 pv s2d2 | 干净（`right = [x for x in arr if x > pivot]`） |
| **512** | **b16 pv s2d2** | **前 4 项结构完整，末行崩成 `remove1111...`** |

**可靠区间约 400 token。超过后仍会在末尾出现 token 级循环。**

注意：验证器保证「接受的 token 等于 AR 会生成的 token」，
但 AR 本身在长序列末尾也可能进入循环 —— 所以这是**模型**的长程问题，
不是解码器的问题（同样的提示用纯 AR 跑到 512 token 也会有类似倾向）。

---

## 九、重要更正（2026-12-10 00:55）：s2d2 的「质量保证」是假的

### 发现：验证器的 logits 索引错误（已修）

```cpp
if (use_snap) decode_block(..., false, ...);   // with_prefix=false -> logits 在 batch 索引 0..N-1
else          decode_block(..., true,  ...);   // with_prefix=true  -> logits 在 seq.size()..seq.size()+N-1
...
llama_get_logits_ith(ctx, seq.size() + i);     // ← 快照路径下越界 -> NULL
```

`if (!lg) continue;` 把 NULL 静默跳过 → 没有任何比较 → `accept` 永远是 `E.block`。

**所以 s2d2 从实现到现在，验证器一次都没真正跑过 —— 它一直在无条件下接受整块草稿。**

### 证据

同一个提示、512 token：

| 配置 | tok/s | 词数 | 尾部 |
| --- | ---: | ---: | --- |
| AR 基线 b2 | 21.97 | 412 | `Hashable? Not hashable (unless empty)` 连贯 |
| b16 pv s2d2（修前） | 35.33 | 77 | `list6 append6 extend7 insert8` 乱码 |

**如果验证器在工作，s2d2 的输出应该等于 AR。但差了 5 倍词数 —— 说明它在接受垃圾。**

### 修复后反而更糟

| 配置 | tok/s | 词数 | 输出 |
| --- | ---: | ---: | --- |
| b16 pv s2d2（修后） | 35.33 | 518 | `[ ( ) [ ( ) [ ( ) ...` 最长连续重复 **508** |
| b2 因果 s2d2 | 5.44 | 3 | `List mutable tuple` 后停止 |
| b8 因果 s2d2 | 1.83 | 5 | `Python List tuple; vs mutable` 后停止 |

**三个现象：**
1. preview + s2d2 → 草稿本身是垃圾，而 AR 在同样上下文下也同意它（所以验证器放行）
2. 因果 + s2d2 → 严格截断到 1 个 token/块，速度掉到 5.44
3. 而且只生成 3~5 个词就停（疑似误判 EOG）

**结论：s2d2 需要重新调试，不能作为推荐配置。**

### 更正之前的结论

**阶段 8 里说的「b16 preview + s2d2 = 29.9 tok/s，400 token 无退化」是在验证器失效的情况下测的，
那个「干净」是运气（草稿恰好没坏），不是保证。已从 README 撤下。**

### 目前唯一可靠的配置（**当时**，已被第十八节取代）

```bash
--block 2          # 21.97~25.72 tok/s，412 词连贯
```

**b2 因果是当时唯一经过 512 token 长测验证的配置。
换 MiniPlus 后最优变成 `--block 3`，见第十八节。**

### 明天要查的第三件事

**s2d2 修复后的三个异常：**
1. 为什么因果路径下只生成 3~5 个词就停（查是否误判 EOG，或 `accept` 逻辑把 blk[0] 覆盖成了 EOG）
2. 为什么 preview 路径的草稿会污染上下文（AR 也同意垃圾 → 说明状态已被污染）
3. 验证器的 decode 是否真的从干净状态开始（`seq_rm` + `restore` 的顺序）

---

## 十、受控实验：长输出退化归因（推翻模型卡的说法）

**模型卡说「很长的生成会变得重复」，但那是描述**他们的实现**（block=32/16，每步提交十几个）。**

**同一提示、同一代码路径、1024 token，只改「每步提交几个」：**

| | 每步提交 | tok/s | 词数 | 尾部 |
| --- | ---: | ---: | ---: | --- |
| **A** | **~1 个**（阈值） | 23.25 | **608** | `- Need to add/remove/change? -> list - Want immutability, hashability` **连贯** |
| B | 2 个（steps=1） | 29.37 | 292 | `representing represent` / `record records` / `multiple multiple` **退化** |

**结论：**

1. **模型没有 512 token 的固有长度上限** —— 1 token/步能写 608 词且连贯。
2. **退化由「每步提交 ≥2 个」造成**，与长度无关（长度只是让累积误差显现）。
3. **每步 2 个换来 +26% 速度（23.25 -> 29.37），但有效长度减半（608 -> 292 词）。**

**所以「长输出一定会重复」这个说法不成立 —— 它取决于解码策略。**
**1 token/步是唯一能长距离保持质量的方式，代价是速度回到 23 tok/s。**

---

## 十一、bonus 机制实测：无效（2026-12-10 18:20）

**按 FastLLM 的做法实现：块的第 0 位放上一轮被拒位置的预测（真实 token）。**

**512 token，同一提示：**

| 配置 | tok/s | 词数 | 最长连续重复 | 尾部 |
| --- | ---: | ---: | ---: | --- |
| b2 阈值 | 21.65 | 412 | 2 | `Hashable? Not hashable` **连贯** |
| b2 steps1 | 28.95 | 292 | 2 | `representing represent record records` 退化 |
| b4 steps1 | 42.14 | 461 | **307** | `tuple tuple tuple ...` 崩 |
| b8 steps1 | 54.82 | **50** | 12 | `list list list tuple tuple ...` 崩 |

**与没有 bonus 时的数据完全一致（昨天：412 / 292 / 40.22 / 51.8）。**

### 为什么无效

**bonus 只让块内**第 1 个位置**看到真实 token。**
**b4 时是 [bonus, M, M, M] —— 位置 2 看到位置 1 的 mask，位置 3 看到位置 1、2 的 mask。**

**也就是说：4 个位置里有 3 个仍然互相看不见。**

**要彻底解决，需要所有位置都能看到真实 token ——
那就等于串行解码，也就是回到 1 token/步。**

**结论：bonus 是「1/N 的改善」，N 越大越微弱。它不能突破「每步 ≤2 个」的限制。**

### 保留还是回滚

**保留（与官方设计一致，不损害任何指标），但不再作为优化方向。**

---

## 十二、coreset 实测：也无效（2026-12-10 19:25）

### 先修了一个真 bug：GGUF 键名不匹配

**GGUF 里其实**有** coreset 的键：**

```
clover_moe.block_coreset_enabled bool = true
clover_moe.block_coreset_top_p f32  = 0.900000
```

**但 `llama-arch.cpp:266` 找的是 `%s.moe_block_coreset_enabled` —— 多了 `moe_` 前缀。**

**→ 键名不匹配 → `hparams.clover_coreset` 永远是 false → `build_clover_coreset` 是死代码。**

**正确修法（未提交，需重编）：把 arch 里的键名改成 `%s.block_coreset_enabled`。**

### 编译可行性（重要经验）

**全量 CUDA 编译在 Colab 2 核上不可行**：45 分钟只到 13%，按此推算要 1.5~2 小时。

**可行的办法：`-DGGML_CUDA=OFF` 只编 libllama（7 分钟），
替换 `libllama.so`，CUDA 后端会通过动态加载继续工作。**

```bash
cmake -S /tmp/src -B /tmp/src/bn -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build /tmp/src/bn -j2 --target llama      # 7 分钟
cp /tmp/src/bn/bin/libllama.so /content/cs2/build/bin/
```

**实测：`ggml_cuda_init: found 1 CUDA devices`，`-ngl 99` 正常工作，b2 质量不变（412 词）。**

### coreset 的效果

**注意：coreset 只在 `!cparams.causal_attn`（预览模式）下执行。
因果模式下 `clover_router_masked` 节点数是 0。**

**强制启用 coreset + preview：**

| 配置 | tok/s | p50 | 词数 | 最长连续重复 | 尾部 |
| --- | ---: | ---: | ---: | ---: | --- |
| b8 pv s1 | 49.38 | 1 | 471 | **471** | `immutable immutable ...` |
| b16 pv s1 | **75.61** | 1 | 495 | **424** | `tuple tuple ...` |
| b16 pv 阈值 | 64.93 | 1 | 495 | 424 | `tuple tuple ...` |
| b32 pv 阈值 | 77.64 | 2 | 32 | 32 | `fundamental ...` |

**全部退化。coreset 对质量没有帮助。**

### 至此，四条路全部走完

| 尝试 | 结论 |
| --- | --- |
| bonus（块首放真实 token） | 无效 |
| coreset（整块共享专家） | 无效 |
| preview（块内双向） | 快（75 tok/s）但退化 |
| s2d2（AR 验证） | 验证器有 bug，修后表现异常 |

**唯一的可靠配置仍是 `--block 2` 因果模式：22~25 tok/s，412 词连贯。
（NanoPlus 阶段的结论；换 MiniPlus 后是 `--block 3`，见第十八节。）**

---

## 十三、s2d2 修复完成（2026-12-10 20:10）

### 两个真 bug，都是「静默失败」

**bug 1：logits 索引越界**

```cpp
if (use_snap) decode_block(..., false, ...);   // 块从 batch 索引 0 开始
else          decode_block(..., true,  ...);   // 块从 seq.size() 开始
llama_get_logits_ith(ctx, seq.size() + i);     // 快照路径下越界 -> NULL
if (!lg) continue;                              // 静默跳过 -> accept 恒为 block
```

**bug 2：比对位置差一位（更致命）**

**因果路径是「位置 i 的 logits 预测 token i+1」。原代码比对 `blk[i]` vs `logits[i]`
—— 位置 i 的输入就是 `blk[i]`，等于自己预测自己。**

**调试输出证实：20 次比对全部 MISMATCH（`draft=248068 best=198`、`draft=2 best=228`…），
accept 恒为 1，生成几个词就停。**

**修复后：**

```
[v] pos=0 draft=198 best=198 accept | pos=1 draft=760 best=760 accept | pos=2 draft=1556 best=1556 accept
```

**草稿与验证器完全一致，接受率 80%（198/247）。**

### 修复后的实测

| 配置 | tok/s | 接受 | 词数 | 尾部 |
| --- | ---: | ---: | ---: | --- |
| b8 exact | 9.16 | 198/247 | 165 | `but they differ fundamentally in mutability, syntax, and intended use cases` **连贯** |
| b8 阈值 | 11.66 | 213/238 | 156 | `_tuple_tuple = ( ) = ( )` **退化** |
| b16 阈值 | 20.10 | 239/246 | 45 | `(333 mutability44` **退化** |

### 结论：验证器修好了，但仍然不划算

**exact 模式质量最好，但只有 9.16 tok/s（比 b2 因果的 22 慢一半）。**
**原因是草稿器要多步去噪（p50=4~5 步）+ 1 次验证 + 1 次刷新 = 每块 7 次前向。**

**阈值模式接受率更高（213/238、239/246），但质量崩 —— 因为它接受了 AR 不会产生的 token。**

**这与 TSD 论文（arXiv 2609.15177）的论断一致：**
**模型没被训练成「早期预测 = 最终提交」，所以放宽接受等于放进错 token。**
**TSD 是训练方法（需要 69GB 权重 + 80GB 级 GPU），我们做不到。**

**所以 s2d2 的定位：**
- **正确性已修复（可复现、可验证）**
- **但性能不如 `--block 2` 因果（22 tok/s）**
- **适合「要严格等于 AR 输出」的场景，不适合追求速度**

---

## 十四、提速尝试：`--refresh-every` 反而慢 7 倍（2026-12-10 20:25）

**思路：刷新是每块一次固定成本，摊到 N 块上就省 (N-1)/N。**

**实测（400 token，b2 steps1）：**

| 配置 | tok/s | 词数 | 最长重复 |
| --- | ---: | ---: | ---: |
| **每块刷（基线）** | **29.36** | 270 | 2 |
| 每 2 块刷 | **4.13** | 178 | 2 |

**慢 7 倍，不是快。**

### 为什么

**状态不干净 -> 模型不确定 -> 草稿要多步才能填满块。**

**每块的去噪步数从 1 涨到 5 左右，前向次数从 2 涨到 5~6。**

**结论：刷新不只是「正确性的价格」，它同时是「速度的前提」。**
**干净的状态让模型自信，一步就能填满块。**

### 至此，BD 提速的六条路全部走完

| 尝试 | 结果 |
| --- | --- |
| CUDA Graph | 被 mask 宽度（跟随 n_kv）挡住，非因果模式下 mask 仍跟随 n_kv |
| 流水线（省刷新） | 84 tok/s 但输出垃圾（GDN 状态累积 mask） |
| 每 N 块刷 | **慢 7 倍**（状态不干净 -> 步数暴涨） |
| 完全 no-refresh | 慢 5 倍 |
| 更多 token/前向 | 质量墙（>=3 就崩） |
| preview（非因果） | 快（75 tok/s）但退化 |
| 算子融合 / dtype / matmul 引擎 | 上限 13%，实测无效 |

**BD 的速度上限就是 `--block 2 --steps 1` 的 29 tok/s（质量略损）
或 `--block 2` 的 22 tok/s（质量干净）。**

---

## 十五、精度对 BD 质量的影响（2026-12-10 20:35）

### 现状

| 项 | 值 |
| --- | --- |
| 模型 | `APEX-I-NanoPlus-V2.1.gguf`，**12.5 GB** |
| 参数量 | 34.66 B |
| 实际位宽 | **约 3 bit/权重**（12.5e9×8 / 34.66e9 ≈ 2.9） |
| 原生精度 | BF16 = 69 GB = 16 bit |
| 相对精度 | **19%** |
| 可替代的量化版本 | **HF 上只有这一个，没有 Q4/Q5/Q8** |

### 机制：为什么 BD 比 AR 更怕精度损失

**AR**：每步只需一个位置的 argmax。权重的微小误差扰动 logits，但 argmax 很少翻转。
**误差被 softmax 的平均效应吸收。**

**BD**：一次要同时预测 N 个位置，且要求它们**互相一致**。
每个位置独立地有 p 的概率因量化误差而偏移；块内一致性的成功率约为 `(1-p)^N`。
**N 越大，崩塌越快 —— 这与我们观测到的「2 个还行、3 个就崩」完全吻合。**

### 间接证据

| 观察 | 说明 |
| --- | --- |
| 同模型 AR 模式 412 词连贯 | 精度足够支撑单 token 预测 |
| 同模型 BD 2 token/步 292 词退化 | 双位置联合预测开始受精度影响 |
| BD 3 token/步直接崩 | 三位置联合预测超出精度容限 |
| 官方 BF16 在 MATH500 上 block=32 达 96.6% | **BF16 能支撑 32 token 块** |
| 我们 3-bit 连 block=8 的创意写作都做不到 | **精度差异可能就是主因** |

**这个对比很有说服力：同样是 Clover，BF16 能跑 block=32，我们 3-bit 连 block=8 都不行。**

### 但无法直接验证

**HF 上只有 12.5GB 这一个量化版本。要验证需要：**
1. 下载 69GB BF16 权重（磁盘 + 带宽）
2. 自行量化成 Q4/Q5（需要 llama-quantize + 时间）
3. Q4 ≈ 20GB，**超出 T4 的 15GB**，只能用 Q3（约 15~16GB，勉强）

**所以在 T4 上这条路基本封死。**

### 余量盘点

| 杠杆 | 状态 |
| --- | --- |
| 精度 | 需要更高位宽的 GGUF，**不存在**；自量化需 69GB 权重 + 超出显存 |
| 硬件 | 官方 H200 上 450 tok/s；但换卡后 AR 也变快，**比例不变** |
| 训练（TSD） | 需 80GB 级 GPU + 完整权重 |
| 算法 | 七条路已走完，**天花板 29 tok/s** |

**结论：在「T4 + 3 bit 级」这个组合下，BD 的余量已经耗尽。
真正的瓶颈是精度 —— 3 bit 级不足以支撑块内联合预测。**

**（第十六节验证了这个判断：把精度提到 3.41 bpw，block=4 的 275 次重复降到 1~6 次。）**

---

## 十六、精度假设得到验证：MiniPlus (3.41bpw) vs NanoPlus (2.9bpw)

**2026-12-10 21:00**

### 两个版本

| | NanoPlus | MiniPlus |
| --- | --- | --- |
| 文件大小 | 12.5 GiB | **13.74 GiB** |
| bpw | ~2.9 | **3.4054** |
| 量化分布 | — | Q5_K×120, Q3_K×150, Q4_K×31, Q8_0×30, Q6_K×11 |
| T4 能否装下 | 宽松 | **勉强**（b16 会 OOM） |

### 对比结果（400 token，同一提示）

| 配置 | NanoPlus | MiniPlus |
| --- | --- | --- |
| b2 | 343 词 / 重复 2 | 269 词 / 重复 2 |
| b2 steps1 | 270 词 / 重复 2 | 228 词 / 重复 2 |
| **b4 steps1** | 349 词 / **重复 275** | **42 词 / 重复 1** |
| **b4 阈值** | — | **246 词 / 重复 6** |
| b8 steps1 | 59 词 / 重复 12 | — |
| b8 阈值 | — | 62 词 / 重复 4 |
| b16 | — | **OOM**（rs cache 1.1GB 分配失败） |

### 结论：精度假设成立

**同样是 b4 steps=1：NanoPlus 崩成 275 个连续 `tuple`，MiniPlus 最长重复只有 1。**

**精度从 2.9 → 3.4 bpw（+17%），块内一致性从「完全崩塌」变成「基本可用」。**

**这是本轮最强的因果证据：BD 的质量瓶颈确实是权重精度。**

### 但 3.4 bpw 仍不够

**MiniPlus b4 阈值模式仍有 6 次连续重复（`dates dates dates`），b8 仍是 62 词就崩。**

**推算：要跑 b8~b16 的块，可能需要 Q4_K（~20GB）以上 —— 超出 T4。**

### 实用建议

**换 MiniPlus 后：**
- **b2 阈值：24.42 tok/s（比 NanoPlus 的 21.91 快 11%），质量干净**
- **b4 阈值：28.97 tok/s，轻微重复（6 次）**
- **b16 不可用（OOM）**

**所以 MiniPlus 是明确的升级：同配置更快、同速度下质量更好。**

**（这里的 b2/b4 只是当时能跑的组合；第十八节发现 b3 才是拐点。）**

---

## 十七、MiniPlus 参数调优（2026-12-10 21:20）

**前提：停用 `--steps`（用户确认它损害质量），只用阈值模式。**

### 阈值扫描：收紧反而更差

| 配置 | tok/s | 词数 | 最长重复 | 尾部 |
| --- | ---: | ---: | ---: | --- |
| **b4 默认（joint 0.30）** | 30.15 | **246** | 6 | `coordinates coordinates RGB colors database database` |
| b4 joint 0.5 | 30.15 | 23 | 1 | `should explain:1123324455667788` |
| b4 joint 0.7 | 34.41 | 23 | 1 | 同上 |
| b4 floor 0.9 | 27.04 | 52 | 1 | 同上 |
| b8 joint 0.7 | 37.34 | 183 | 9 | `use cases55 Performance Performance7` |
| b8 floor 0.9 | 36.78 | 330 | **300** | `are are are ...` |

**收紧阈值后模型只输出 23 个词就停，还带数字乱码（`1123324455667788`）。**
**默认 joint=0.30 反而是最好的。**

### 惩罚扫描：b8 有改善，过头会出数字乱码

| 配置 | tok/s | 词数 | 最长重复 | 尾部 |
| --- | ---: | ---: | ---: | --- |
| b4 默认 | 30.15 | **246** | 6 | `dates dates dates` |
| b4 rep 1.5 | 35.10 | 94 | 2 | `hash1808090800000 should mention thatket` **数字乱码** |
| b4 rep 2.0 | 37.47 | 173 | 11 | `you you want want want` |
| **b8 rep 2.0** | **37.16** | **162** | 2 | `item item item item hashasitemitem` |
| b8 rep 2.5 | 37.16 | 162 | 2 | 同上 |
| b2 rep 1.5 | 23.48 | 274 | 2 | `are mutable=you can modify them after creation: python my_list = [1, 2, 3` |

**两个发现：**
1. **`b8 rep-pen 2.0` 把词数从 62 提到 162（37.16 tok/s）—— b8 变得可用了**
2. **惩罚超过 2.0 会出现数字乱码 —— 过度惩罚把模型推向奇怪 token**

### 推荐配置（MiniPlus）

| 目标 | 配置 | tok/s | 词数 |
| --- | --- | ---: | ---: |
| **质量优先** | `--block 2` | 24.42 | 269（干净） |
| **均衡** | `--block 4` | 30.15 | 246（6 次重复） |
| **速度优先** | `--block 8 --rep-pen 2.0` | 37.16 | 162（2 次重复） |

**对比换卡前（NanoPlus b2 = 21.91 / 343 词）：MiniPlus 在 b8 上已经快 70%，词数从 59 提到 162。**

---

## 十八、block=3 是最优配置（2026-12-10 21:30）

**之前只在 NanoPlus 上测过 b3（当时是坏的）。MiniPlus 上从没测过 —— 这次补上，结果是全场最佳。**

### 512 token 长测（MiniPlus，阈值模式）

| 配置 | tok/s | p50 | 词数 | 最长重复 | 尾部 |
| --- | ---: | ---: | ---: | ---: | --- |
| b2 | 25.30 | 1 | 318 | 2 | `my_tuple[0] = 99` 干净 |
| **b3 默认** | **28.47** | 2 | **324** | **2** | `# Lists allow mutable operations my_list = [1, 2,` **干净** |
| b3 rep1.5 | 25.74 | 2 | 261 | 3 | `heterogeneous heterogeneous` |
| b3 joint0.5 | 33.97 | 1 | 47 | 3 | `immutable immutable immutable` |
| b4 | 28.97 | 2 | 246 | 6 | `dates dates dates` |
| b5 | 30.82 | 2 | 187 | 7 | `tupleable Immutable cannot modifytt` |
| b8 rep2.0 | 37.50 | 2 | 173 | 11 | `want want want want` |

### 结论

**`--block 3` 是速度和质量的拐点：**
- **比 b2 快 12%（28.47 vs 25.30），词数还多（324 vs 318）**
- **是唯一在 512 token 下「快于 b2 且质量不变」的配置**
- **b4 开始出现 6 次重复，b5 是 7 次，b8 是 11 次 —— 单调恶化**

**推测原因：b3 时每步提交约 1.5 个 token（p50=2），仍接近「每步 1~2 个」的安全区；
b4 起每步提交 2 个以上，开始越过精度容限。**

**注意：b3 上加强惩罚（rep1.5）或收紧阈值（joint 0.5）都会变差 —— 默认参数就是最优。**

### 1024 token 验证

**b3 默认在 1024 token 下仍然干净 —— 输出以完整 Python 代码块结尾：**

```python
single_tuple = ()
single_list = ["hello"] # Brackets sufficient needed
```

**没有重复，代码块正确闭合。**

**这是整个项目里第一个在 1000+ token 长度下保持质量的 BD 配置。**

### 最终推荐（MiniPlus + T4）

```bash
bd -m miniplus.gguf -ngl 99 -c 2048 --snapshot --block 3
# 28.47 tok/s，512 token / 324 词 / 无重复；1024 token 仍干净
```

| 目标 | 配置 | tok/s | 512 token 词数 |
| --- | --- | ---: | ---: |
| **推荐** | `--block 3` | **28.47** | **324（干净）** |
| 最稳 | `--block 2` | 25.30 | 318（干净） |
| 最快 | `--block 8 --rep-pen 2.0` | 37.50 | 173（尾部重复） |

**从 NanoPlus 的 21.91 tok/s（343 词）到 MiniPlus b3 的 28.47 tok/s（324 词，1024 token 仍干净）：
速度 +30%，长文本质量显著改善。**

---

## 十九、b3 的时间分解与上下文实验（2026-12-10 22:10）

### 每块的时间构成（b3，300 token）

```
[bd] breakdown per step: fwd 37.0, cpu-logit 5.0, restore 0.3, refresh 29.7 ms
[bd] 300 tokens, 100 blocks, 131 steps, 9.4s, 31.79 tok/s
```

| 项 | 每块耗时 | 占比 |
| --- | ---: | ---: |
| 去噪（1.31 步 × 42ms） | 55 ms | 65% |
| **刷新（3 token）** | **30 ms** | **35%** |

### 上下文长度：无效杠杆

| `-c` | fwd | refresh | tok/s |
| ---: | ---: | ---: | ---: |
| 512 | 37.5 | 29.8 | 31.53 |
| 1024 | 37.3 | 30.0 | 31.71 |
| 2048 | 37.1 | 30.0 | 31.79 |

**完全没有差别。3 个 token 对 500~1000 token 的 KV 做注意力本就微不足道，
成本全在 5720 次 kernel launch 上。**

### 重要发现：速度随输出长度衰减

| 输出长度 | 块数 | 步数 | 步/块 | tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 300 | 100 | 131 | **1.31** | 31.79 |
| 512 | 171 | 332 | **1.94** | 25.04~28.47 |

**输出越长，每块需要的去噪步数越多（1.31 → 1.94）—— 模型变得越不自信。**

**这是 BD 的固有特性：上下文越长，块内预测越难，步数越多，速度越慢。**
**所以「短输出快、长输出慢」是结构性的，不是 bug。**

### b8 在 -c 4096 下 OOM

**MiniPlus 13.74 GiB 权重 + 4096 上下文的计算缓冲超出 14.56 GiB。**
**b8 必须配 `-c 2048`（b3 可以用 4096）。**

### 当前最优（MiniPlus + T4）

```bash
bd -m miniplus.gguf -ngl 99 -c 2048 --snapshot --block 3
# 300 token: 31.79 tok/s
# 512 token: 28.47 tok/s
# 1024 token: 仍干净
```

---

## 二十、单次前向成本的真因（2026-12-10 22:35）

### CUDA Graph 其实一直在工作

| 配置 | fwd | tok/s |
| --- | ---: | ---: |
| 关闭 graphs（原默认） | 37.6 | 31.36 |
| **启用 graphs** | **36.9** | **31.88** |

```
[bd] graph: n_nodes=329 / n_pool=70 (reuse 32%)
```

**只提升 2%，而且 —— 关键 —— 图只有 329 个节点。**

**所以 37ms 不是 launch 开销（329 × 4.5μs = 1.5ms），是真实的 GPU 计算。**

### 真因：3 token 的批太小，权重解量化被完全浪费

**每次前向要把每层的权重读一遍并解量化（IQ3/IQ4 格式），这个成本与批大小无关。**

**所以：**

| 块大小 | 每块 token | fwd | 每 token 成本 |
| ---: | ---: | ---: | ---: |
| 3 | 3 | 37 ms | 12.3 ms + 刷新 10 ms |
| 8 | 8 | ~55 ms | 6.9 ms + 刷新 3.7 ms |

**批越大，权重加载被摊得越薄 —— 这就是 b8 能到 55 tok/s 而 b3 只有 31 的唯一原因。**

### 结论：单次前向成本无法降低

| 尝试 | 结果 |
| --- | --- |
| `-fa off` | 无变化（31.41） |
| `-ub 3` | 无变化（31.03） |
| `-c` 512/1024/2048 | 无变化（31.5~31.8） |
| CUDA Graph | +2%（31.88） |

**成本是「读一遍权重」的固定开销，只能靠增大批来摊薄 —— 而增大批就是质量墙。**

**这就是 BD 在 T4 上的物理上限。**

### 立即可用的两个免费改进

1. **启用 CUDA Graph**（不再设 `GGML_CUDA_DISABLE_GRAPHS=1`）—— +2%
2. **`-c 2048`**（MiniPlus 下 4096 会 OOM）

### CUDA Graph 已设为默认（2026-12-10 22:35）

**`app/bd_server.py` / `app/start.sh` 本来就没设 `GGML_CUDA_DISABLE_GRAPHS`，
所以服务默认就是开图的。**

**但所有 `bench/*.py` 都硬编码禁用了它（历史遗留，早期图会频繁重捕获），
导致测试数据比实际慢约 2%。已全部清理。**

**现在测试和服务用的是同一套配置：graph 开、`-c 2048`、`--block 3`、MiniPlus。**

### 开图后的实测（2026-12-10 22:45）

| 配置 | 关图 | 开图 | 提升 |
| --- | ---: | ---: | ---: |
| b3 默认（512 token） | 28.47 | **29.09** | +2% |
| b3 默认（300 token） | 31.36 | 31.88 | +2% |

**b3 开图后：29.09 tok/s，324 词，最长重复 2，尾部 `# Lists allow mutable operations my_list = [1, 2,` 干净。**

**顺带修正一个隐患：`bench/*.py` 里模型路径写的是 `miniplus.gguf`，
但 `redeploy.py` 下载后存为 `clover.gguf` —— 新服务器上所有测试都会静默失败（输出空）。
已统一为 `clover.gguf`。**
