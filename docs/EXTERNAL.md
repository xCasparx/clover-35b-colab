# 外部实现的对照（2026-12-10 凌晨整理）

> 来源：用户提供的 GitHub 搜索结果的四个仓库。这里只记录**对我们有直接价值**的部分。

---

## 一、CMF / Cortiq —— 最重要的发现

仓库：https://github.com/infosave2007/cmf/

**这是目前唯一给出「Clover 两条路径对比数据」的实现。**

### 它的默认选择：因果，不是块扩散

> 0.8.52 说明：**"The block-diffusion model now takes its ordinary causal path by default,
> with the release's response penalties."**

**作者把默认从「块扩散去噪」改成了「普通因果路径」。**

### 性能对比（同一张 RTX 5090）

| 版本 | 模式 | 散文 tok/s | 代码 tok/s |
| --- | --- | ---: | ---: |
| 0.8.40 | 块扩散去噪（32-token 块） | ~26 | 80~95 |
| **0.8.52** | **因果路径（默认）** | **120** | **120** |

**因果路径比去噪快 4.6 倍。**

### 对我们的意义

**这不是我们实现的问题 —— 是块扩散本身在这个模型上就比因果慢。**
我们的数据（AR 39 vs BD 25，1.56x）方向和它一致，只是 T4 上差距更小
（因为 T4 是 launch-bound，两者的绝对速度都被压低了）。

**所以「BD 超过 AR」这个目标，连厂商生态里的高速实现都放弃了。**

### 其他可借鉴的

- **增量 prefill**：多轮对话只 prefill 新增部分（2.3k 历史从 11s 降到 0.6s）
- **O(1) 固定状态注意力**（`--o1`）：固定大小状态换内存，有质量代价
- **MoE 专家按需分页**：路由选中的专家才从磁盘载入
- 0.8.40 的 denoise 模式：**Vulkan 上每次去噪 pass 是一次 GPU 提交** —— 这正是我们缺的（CUDA Graph）

---

## 二、FastLLM —— 自投机的完整工程细节

仓库：https://github.com/ztxz16/fastllm/blob/master/docs/clover.md

**这是目前最详细的一份 Clover 推理实现文档，包含大量我们没做的细节。**

### 默认配置（与我们对比）

| 项 | FastLLM | 我们 |
| --- | --- | --- |
| 块宽 | **16**（自投机） | 2（因果） |
| 接受规则 | **`threshold`，accept_ratio=1, accept_delta=0.6** | exact（严格匹配） |
| 支持的块宽 | 1, 2, 4, 8, 16, 32 | 任意 |
| 精度（SM75） | **FP16**（权重/激活/卷积历史/KV），归一化/SSM 状态/累加 FP32 | 跟随 GGUF 量化 |
| coreset | **每请求独立保留** | 未启用（死代码） |

### 关键实现细节（明天要看的）

**1. 部分接受时的状态回滚（最重要）**

> "Preview 只读已提交状态；**部分接受恢复对应前缀的卷积及 GDN 状态**，
> 并**截断 Attention KV 的逻辑长度**。"

> "至少 8 个请求、16/32-token 验证块的 GDN 快照**保存初始 FP32 状态及逐 token 更新记录**；
> 部分接受时**按原有舍入顺序重建状态**，避免逐 token 保存完整矩阵。"

**我们做的是：`restore()` 回到块起点，再重编已接受的前缀。**
**理论上等价，但他们强调「按原有舍入顺序重建」——
如果我们的重编路径和原始递推的舍入顺序不同，就会累积误差。
这可能就是长输出退化的原因。**

**2. 接受规则的具体公式**

`threshold` + `accept_ratio=1` + `accept_delta=0.6` —— 不是严格的 argmax 匹配，
而是「候选置信度 vs 验证行置信度」的阈值比较。我们只实现了 exact。

**3. coreset 是每请求独立的**

> "各请求的可写 KV、循环状态、**coreset** 和接受前缀相互独立"

**说明 coreset 是设计的必需部分，不是可选优化。我们的死代码问题需要修。**

**4. KV 扩容策略**

> "Attention KV 在 256 token 以内按 256 预留，之后按 1024 token 扩容"

**这个和我们的 CUDA Graph 问题相关 —— 固定的扩容档位意味着**形状是分桶的**，
理论上可以按桶捕获图。我们的 mask 宽度跟着 n_kv 连续变化，所以图无法复用。**

**5. 其他**

- prefill 最多 4096 token 一块，大块按 512 对齐
- GDN 有 SM80+ 的 64-token 分块算法（Tensor Core + FP64 门控前缀和）
- 未启用整模型 CUDA Graph（只用了 MoE 子图），`FASTLLM_CUDA_GRAPH=0` 可关
- SM90+ 用 CUDA PDL 隐藏相邻 kernel 的发射开销

---

## 三、另外两个仓库

**`686f6c61/radar-huggingface-dataset`** —— 是数据集元数据（HF 模型卡片索引），
里面是 Clover 的 README 副本，无技术内容。

**`simplexai-labs/PolyStrata`** —— 只在一个多语言 README 的列表里提到 Clover，
没有实现细节。

**这两个可以忽略。**

---

## 四、明天要做的事（按优先级）

### P0：搞清楚「部分接受的状态回滚」

**FastLLM 的做法**：保存初始 FP32 状态 + 逐 token 更新记录，按原舍入顺序重建。

**我们的做法**：`restore()` 到块起点 → 重编已接受前缀。

**要验证的**：重编路径和原始递推的数值是否一致。
方法：对一个固定前缀，比较
(a) 直接递推 N 个 token 的状态
(b) 递推 M 个 token → restore → 重编 N-M 个 token 的状态
两者的 L2 差异。如果非零，说明舍入路径不同 → 长输出累积漂移。

### P1：修 coreset（死代码）

FastLLM 明确把 coreset 当必需组件。补上 loader 读取 + 强制启用（`bench/build_coreset.py` 已就绪）。

**注意编译必须加 `-DCMAKE_CUDA_ARCHITECTURES=75`**，否则 40+ 分钟编不完。

### P2：实现 `threshold` 接受规则

`accept_ratio=1, accept_delta=0.6`。我们只有 exact（严格 argmax 匹配），
过于保守会导致接受率低、速度慢。

### P3：评估「是否还要做 BD」

**CMF 用因果路径跑到 120 tok/s，是去噪模式的 4.6 倍。**
如果我们的目标只是「在 T4 上跑得最快」，那么**优化 AR 路径**可能比死磕 BD 更划算。

**这个判断需要用户拍板。**

---

## 五、补充：两个之前被我忽略的仓库（其实第一个很有价值）

### OxBee 模型卡（西语，但技术细节完整）

**1. 模型卡自己承认长输出会重复 —— 这是官方答案**

> "Generaciones muy largas pueden volverse repetitivas; el modelo incluye controles de
> repetición y sesgos de finalización activados por defecto para mitigarlo, pero son
> **controles suaves y no garantizan ausencia de repetición**."

**「很长的生成会变得重复……这些是软性控制，不保证不出现重复。」**

**→ 我们观测到的「400 token 干净、512 token 末行崩」是模型的固有性质，不是解码器的 bug。**
**这解释了为什么调阈值/惩罚/温度都无效。**

**2. coreset 的准确定义（设计必需，不是可选优化）**

> "selección de expertos a nivel de bloque durante el desenrutado
> (`moe_block_coreset_enabled=true`, `moe_block_coreset_top_p=0.9`),
> que **agrega las puntuaciones de enrutamiento de los top-8 candidatos de cada token**
> y restringe el enrutamiento a un **subconjunto compartido de expertos por bloque**."

**把每个 token 的 top-8 路由分数聚合，限制到「每块共享的专家子集」。**
**这正是「让整块共享专家集合」——和我的推测一致，而且是训练时就在用的机制。**

**3. 官方 backends 的定位：自投机解码**

> "soporte de backends de inferencia propios (SGLang y llama.cpp)
> para **decodificación autoespeculativa**"

**→ 官方预期用法就是 s2d2（草稿 + 验证），不是纯去噪。**
**所以修 s2d2 是走官方路径，优先级应该最高。**

**4. 其他确认**

- 默认 `block_size=32`、`threshold=0.95`
- 「若无位置超过阈值，填充最可靠的那个」——与我的实现一致
- 双向块注意力 + 因果前缀；额外学习的 GDN 参数包括**右卷积权重**和 **softmax 控制**

### PolyStrata（VecSzn，基于 Strata + llama.cpp/ggml 组件）

**Clover 的实测数据：**

| 硬件 | 写 | 读 |
| --- | ---: | ---: |
| RTX 4090 D | **250 tok/s** | 9,891 tok/s |
| 8GB 笔记本 | 83 tok/s | 2,242 tok/s |

- 默认量化 **Q3_K_M**（13~21 GB），另有 APEX-I-NANOPLUS / Q4_K_M
- 纯文本；支持 `--ram-experts-mib`、`--lock-experts` 做显存/内存精细控制

**250 tok/s 在 4090 上，按算力折算到 T4 约 30~50 tok/s —— 和我们的 AR 39 吻合。
所以那个 250 大概率是因果路径，不是去噪。**

### 结论修正

**之前把这两个仓库归为「可忽略」是错的。** OxBee 模型卡给了两个关键确认：
1. 长输出重复是模型性质（不是我们的 bug）
2. 官方 llama.cpp/SGLang 支持是给自投机解码的（所以 s2d2 才是正道）

---

## 六、FastLLM 源码（最重要的技术参考）

文件：`src/models/clover_generation.cpp`、`include/models/clover_sampling.h`

### 自投机的一步（`Step`）

```cpp
int width = o.width;                       // 默认 16
while (width > capacity - position) width /= 2;

std::vector<int> candidates(width, maskToken);
candidates[0] = r.bonus;                   // ← 第 0 位是上一步的 bonus，不是 mask！

if (width > 1) {
    ForwardLogits(candidates, kv, /*preview=*/true, logits);   // 预览：不提交状态
    r.Penalize(...);
    auto stats = r.Summarize(...);
    for (int i = 1; i < width; ++i) candidates[i] = stats[i].token;  // 填候选
}
ForwardLogits(candidates, kv, /*preview=*/false, logits, false, &r.snapshots); // 验证：写 KV + 每位置快照
return r.Accept(*this, ctx, logits, candidates);
```

**关键：只有 2 次前向。验证前向同时完成「写真实状态」和「逐位置快照」，
没有我们这种额外的 refresh 前向。**

### 接受 + bonus + 回滚

```cpp
int accepted = Accepted(candidates, stats.data());
bonus = Sample(m, ctx, logits, accepted, stats[accepted].token);  // 从被拒位置采一个 token
m.RestorePrefix(ctx.pastKeyValues, snapshots, accepted + 1);      // 只保留 accepted+1 个位置
return AcceptedOutput(candidates, accepted);   // 返回 candidates[1..accepted] + bonus
```

**两个我们没做的关键设计：**

**1. `candidates[0] = bonus`**
上一轮被拒位置采样的 token，作为下一轮块的第 0 位。
**块不是全 mask，而是 [bonus, M, M, ...] —— 已经有一个真实 token 打底。**
我们每块都是全 mask，这是差异。

**2. 被拒的 token 不浪费**
从被拒位置（第 `accepted` 行）采样一个 token 作为 bonus，
下一轮直接用它开头。**每个前向产出的信息都被利用了。**

### 接受规则（`Accepted`）

```cpp
int accepted = 0;
while (accepted + 1 < (int)candidates.size()) {
    const auto &s = stats[accepted];
    bool accept = options.exact ? candidates[accepted + 1] == s.token :
        s.probability > 0.f &&
        s.probability >= std::min(options.acceptRatio,          // 1.0
                                  options.acceptDelta * std::exp(-s.entropy));  // 0.6 * e^(-H)
    if (!accept) break;
    ++accepted;
}
```

**默认参数（`CloverOptions`）：**

```cpp
bool   speculative  = false;
int    width        = 32;      // 低置信度模式
float  threshold    = 0.95f;
bool   exact        = false;
float  acceptRatio  = 1.f;
float  acceptDelta  = 0.6f;
float  presence     = 0.9f;
float  frequency    = 0.f;
float  lengthPenalty = 10.f;   // 长度惩罚（8192 起，窗口 8192）
float  thinkBias     = 10.f;   // 思考结束偏置（4096 起，窗口 4096）
```

**注意：`probability >= min(1.0, 0.6 * exp(-entropy))` —— 熵越高阈值越低（越宽松）。
这不是保持分布的 rejection sampling，是官方的阈值近似。**

### 低置信度模式（`--speculative_algorithm off`）

```cpp
if (r.block.empty()) { r.block.assign(o.width, maskToken); r.pending.assign(o.width, true); }
ForwardLogits(r.block, kv, /*preview=*/true, logits);   // 始终预览，不提交
for (i) if (r.pending[i] && confidence[i] > o.threshold) { commit; }
if (!transferred && best >= 0) { commit best; }        // 至少一个
if (still pending) return {};                          // 没填满，下一步继续
r.commit.swap(r.block); return r.commit;
```

**块填满后，下一次调用先把 `r.commit` 前向写入真实状态，再开新块。**
**所以「提交块的真实状态」是延迟到下一步做的 —— 省掉一次独立前向。**

### 对我们直接有用的四条

| # | FastLLM 的做法 | 我们的现状 | 价值 |
| --- | --- | --- | --- |
| 1 | **`candidates[0] = bonus`**（被拒位置采样的 token 打底） | 每块全 mask | **高**：块内已有真实 token，一致性更好 |
| 2 | **验证前向兼做状态写入 + 逐位置快照，然后 `RestorePrefix(accepted+1)`** | 去噪 + 独立 refresh | **高**：省一次前向 |
| 3 | **接受规则 `p >= min(1, 0.6·e^(−H))`** | 只有 exact | 中：接受率更高 |
| 4 | **低置信度模式：提交块的真实状态延迟到下一步** | 立即 refresh | 中：省一次前向 |

**第 1 和第 2 条如果实现，理论上能把「2 次前向/块」压到「2 次前向但产出更多 token」，
而且块内一致性更好 —— 这可能同时改善速度和长文本质量。**
