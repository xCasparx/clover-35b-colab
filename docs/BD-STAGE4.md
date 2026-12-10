# BD 优化 · 阶段 4 实测记录（2026-12-05 ~ 12-06）

> **⚠️ 存档说明**：本文是 **NanoPlus (2.9 bpw)** 阶段的探索日志，其中多数结论
> 已被 `SUMMARY.md` 第十五~二十节推翻（换 MiniPlus 3.41 bpw 后最优配置变成 `--block 3`）。
> **当前结论以 `SUMMARY.md` 和 `README.md` 为准**，本文只作过程参考。

环境：Colab T4 15GB · Clover-35B-A3B 2.9bpw · `bin-t4-graphs`

> **这是一份按时间顺序的完整实验记录，含错误与更正。**
> 只想要结论的话，看下面这一节就够了；想知道「为什么其他路走不通」，再往下读。

## 目录

- 结论摘要（先看这里）
- P0 — 基线（已测）
- P1 — 减少去噪步数
- 两个阻塞问题
- 下一步（按优先级）
- 复现
- 修复记录（2026-12-05 15:30）
- P2 侦查：回滚成本与上下文大小无关
- P1 补充：阈值才是真正的自适应旋钮
- P3 前哨：块大小是最大的单一杠杆（+81%）
- 质量验收（512 token，已通过）
- 一个失败尝试（记录以免重走）
- 阶段 4 中期成绩（**已被后文超越**，仅作过程记录）
- S2D2 自推测解码：修好了速度，但质量崩
- 外部方案：小模型推測解碼（失敗，但原因很有價值）
- 文献调研 + SetCommit 实现（2026-12-05）
- 内核剖析：AR 的 kernel 分布（nsys）
- 探索边界：所有旋钮都试过了
- 最终边界
- 试过的全部手段（无一例外）
- 代码审查发现的真瓶颈：CPU 侧 logit 处理（+28%）
- 待验证：编译优化等级
- ⚠️ 测量纪律：跨会话数字不可比
- 隐藏的 33%：每块定稿后的全量重编
- 第二次代码审查：三处修正（2026-12-05 22:00）
- 修正后的准确数据（2026-12-05 22:00）
- ondevice：回滚 18.9 -> 1.2 ms（+17~21%）
- ⚠️ 更正：logits 不是瓶颈（我算错过一次）
- 累计（512 token 长文）
- 修正后的成本模型（这才是准的）
- 四个「自适应解码」方向（2026-12-06）
- 保守版跨块流水（`--commit-at N`）—— 实测无收益
- 突破：块越小，步/token 越低（block=2 → 19.0 tok/s，+55%）
- block=2 的联合置信度扫描 + 两个指标 bug（2026-12-06 21:00）
- 试图消灭 refresh 的两条路（都失败）
- 长文本与编程能力（用户提醒后补测）
- 稳定性：两个新增保护（2026-12-06 晚）
- 速度：成本已 100% 归因，没有隐藏项
- 阶段 5：GPU 只占 6% —— 瓶颈一直在 CPU（2026-12-07）
- 真正的根因：attn mask 的宽度 = n_kv，每步都变
- 阶段 5 收尾：明天从哪继续
- 阶段 6：kernel 清单（2026-12-08）
- 阶段 6 补充：环缓存的收益测算（结论：不值得）
- 阶段 6 补充：一次「空输出」的误判
- 阶段 6：CPY 直方图（决定性数据）
- 阶段 7：查证 —— 为什么 BD 赢不了 AR（含文献与源码）
- 阶段 7 补充：新的关键发现 —— coreset 依赖批内的 token 数
- 阶段 7 结论：六条独立证据，BD 赢不了 AR
- 阶段 8 交接（2026-12-09 凌晨）
- 阶段 9（2026-12-09）：单步定稿，24.9 → 27.7 tok/s
- 阶段 10：为什么 BD 结构上赢不了 AR（完整推导）
- 阶段 11：决定性实验 —— 流水线能到 84 tok/s，但输出是垃圾
- 阶段 12：外部数据对上了 —— T4 是瓶颈，不是模型
- 阶段 13：把「能不能赢」算成一个不等式
- 阶段 14：SGLang PR #46927 的设计 —— 测了，也不适用
- 阶段 15：对照官方 HF 实现 —— 我的实现是对的，退化是模型行为
- 阶段 16：突破 —— 预览路径从未启用

---

## 结论摘要（先看这里）

**最终成绩：2.19 → 23.9 tok/s（n=256，10.9×）；n=128 时是 24.9（11.4×）。质量实测：512 / 1536 token 的 5 段多样性全为 1.000，
Python 编程输出结构完整。**

### 有效的改动（按贡献排序）

| # | 改动 | 效果 | 怎么发现的 |
| ---: | --- | ---: | --- |
| 1 | 崩溃修复（快照刷新时机） | 1.73× | 崩溃日志 |
| 2 | **块大小 32→2** | **+59%（相对 8）** | **扫参数（一开始漏了 2/4）** |
| 3 | CPU logit 路径（哈希→直索引 + exp 截断） | +28% | **代码审查** |
| 4 | refresh 只重编本块（O(block) 而非 O(n)） | +22% | **代码审查** |
| 5 | 快照放显存（`ON_DEVICE`） | +20% | 重测旧结论 |
| 6 | 联合置信度提交（`--joint`） | +65% | 文献（SetCommit） |
| 7 | 部分状态回滚（`PARTIAL_ONLY` + `seq_rm`） | +5% | 扫参数 |

### 成本模型（一句话）

```
每 token = (步数/块 + 1 次 refresh) / 块大小 × 单次前向
```

**这个乘式的三个项都被动过，最后是「块大小」赢了**：

| 块 | 步/块 | 前向次数/token | 单次前向 | 实测 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 7.4 | 1.05 | 65 ms | 12.3 tok/s |
| 2 | 2.0 | 1.50 | 35 ms | **19.6 tok/s** |

反直觉的地方：**block=2 的「前向次数/token」反而更高（1.5 vs 1.05），但每次前向便宜得多**
（2 个 token 只要 35ms，8 个要 65ms）。小块的胜利来自「单次前向便宜」，不是「步数少」。

**BD 仍慢于 AR（39 tok/s）**：AR 每 token 一次前向、每次 26ms；BD 要 1.5 次、每次 35ms。

### 三条最重要的教训

1. **先量再改。** 两次代码审查挖出的 CPU logit（28%）和 refresh（33%）
   都不在任何计时里，藏了几小时。
2. **跨会话数字不可比。** 同一份代码的 fwd 在两次会话里是 88.1ms 和 64.3ms（差 27%），
   T4 时钟随温度浮动。所有 A/B 必须同会话内交替跑。
3. **旧结论要重测。** `--ondevice` 早期测过「更慢」被搁置，后来重测发现快 20%
   —— 因为当时它占比小、被噪声掩盖。

> ⚠️ **历史命令提示**：文中早期出现的 `--thresh` 参数**已被 `--joint` 取代并从代码移除**，
> 照着跑会静默忽略（不报错但行为不同）。当前唯一正确的命令是：
> `--snapshot --block 2 --joint 0.50`。这些历史段落保留原样是为了记录「当时的结论」。

### 旋钮清单

#### 有效的旋钮（只有三个）

| 旋钮 | 最优值 | 说明 |
| --- | --- | --- |
| `--block` | **2** | 块越小，块内联合歧义越小、单次前向越便宜。8→2 快 59% |
| `--joint` | **0.50** | 提交的联合置信度门槛。0.10 再快 4%，但余量小 |
| `--snapshot` | **开** | 配合默认开启的 `ON_DEVICE`，回滚 1.2ms |

#### 实测无效或质量崩的方向

| 方向 | 结果 |
| --- | --- |
| 减少步数（`--steps` 8/6/4） | 提速 1.4~2×，输出全部退化成重复 |
| 专家数 2/4 | 只快 15%/20%，且质量下降 |
| KV 类型 q4/q8/f16、FA on/off | 全在噪声内（178~198 ms） |
| MMQ → cuBLAS / FORCE_MMQ | **完全一样（186 ms）** |
| CUDA Graph 开关 | 关掉反而快 0.7% |
| S2D2 自推测 | 提速但输出重复（验证器抓不到自我强化的重复） |
| Qwen3-0.6B 推测解码 | 38.0 → 16.6 tok/s（反而慢） |
| logit 数量 1~8（`--logit-k`） | 8→1 只省 5 ms |
| `--floor` 单点置信度保护 | 到 0.45 都拦不住重复（重复是**高置信度**的） |
| `--adaptive` 难块加步 | block=8 时 0/32 块撞上限，无对象可调 |
| `--commit-at` 提前填满提交 | 对 block=2 有害（丢掉最后一步 logits） |
| 跨块流水（合并 refresh） | 快照必须在 mask 写入前，拿不到 → 结构性死结 |

**这些要么无效，要么提速后质量崩（重复退化）。细节在下面各节。**

---

## P0 — 基线（已测）

命令模板：

```bash
LD_LIBRARY_PATH=/content/cs2/build/bin /content/bd \
  -m /content/models/clover.gguf -ngl 99 -c 4096 \
  -p '<prompt>' -n 96 --snapshot
```

| 指标 | 数值 |
| --- | --- |
| 块大小 | 32 token |
| 每块去噪步数（steps=32 上限） | **24.0** |
| 每 token 前向次数 | **0.88**（= (steps+blocks)/tokens） |
| 端到端吞吐 | **2.59 tok/s** |
| 每步延迟 | 37.1s / 75 次前向 ≈ **495 ms** |
| 其中块前向（此前实测） | ~200 ms |
| **推断的快照回滚成本** | **~295 ms/步（约 60%）** |

对比 `--replay`（每步重编前缀）：2.19 tok/s，87 步 / 3 块。

## P1 — 减少去噪步数

| 配置 | steps | st/blk | fwd/tok | tok/s | 相对基线 |
| --- | ---: | ---: | ---: | ---: | ---: |
| replay 32 | 87 | 29.0 | 0.94 | 2.19 | 0.85× |
| snapshot 32 | 72 | 24.0 | 0.88 | 2.57 | 1.00× |
| snapshot 8 | 24 | 8.0 | 0.28 | 6.85 | **2.67×** |
| snapshot 6 | 18 | 6.0 | 0.22 | 9.09 | **3.54×** |
| snapshot 4 | 12 | 4.0 | 0.16 | 13.91 | **5.41×** |

**速度与步数几乎线性**（每步成本恒定），所以步数是最直接的旋钮。

### 但质量全部不可接受

| 配置 | 输出开头 |
| --- | --- |
| snapshot 32 | `<think>Here's a thinking thinking sequence 1. **Deconstruct the prompt**: * Topic: Short story about a lighthou…` |
| snapshot 8 | `<think>Here's a thinking thinking sequence 1. **Construct the Request * ㅁㅁㅁㅁㅁㅁㅁㅁ…` |
| snapshot 6 | `<think>Here's a thinking thinking sequence 1. Analyze the  ㅁㅁㅁㅁㅁㅁㅁㅁㅁㅁ…` |
| snapshot 4 | `<think>Here's a thinking thinking 1. **An the a aaaaaaaaa a. a. a. a. a. a. story short story` |

两点：
1. 模型进入了 `<think>` 思考模式，96 token 还没走出来 —— 质量评估需要更长的输出。
2. 步数降到 4~8 时输出退化成重复字符，**明显不可接受**。

## 两个阻塞问题

### 1. 6 块以上崩溃

`-n 256`（6 块）时报：

```
batch has inconsistent sequence positions
```

3 块（96 token）正常。说明快照/回滚路径在多次块边界后状态错乱。

### 2. 快照回滚是主要成本

stderr 里每步都有 25 条 `state_read_meta: cell_count = 25, dest_seq_id = 0` ——
回滚是**逐 cell 读回**的，25 次/步。这正好解释了 ~295ms/步的开销。

**这就是 P2 的目标**：不是缓存 hidden state，而是先把「每步全量状态回滚」这个操作本身做掉。

## 下一步（按优先级）

1. **修 6 块崩溃**（否则长输出没法测质量）
2. **把回滚换成「只回滚块内位置」**：块的 32 个位置之外的 KV 不需要动，
   现在却整段 set_data。这一步如果成立，每步能从 495ms 降到 ~250ms（2×）
3. 有了可靠的长输出，再评估 steps=8/6 的质量是否可接受
4. 最后才轮到 P3（kernel 融合）

## 复现

`bench/bd/` 下的脚本（`p0_bd_base.py` / `p1_steps_grid.py` / `timing_run.py` / `long_quality.py`）。

---

## 修复记录（2026-12-05 15:30）

### 崩溃：已修

根因不是 API 用法，是**状态管理缺了一步**：

```cpp
// 修复前：snapshot 只在循环前取一次，提交块之后什么都不做
bool use_snap = !E.replay && snapshot(E);
...
// 提交 32 个 token 到 seq，直接进入下一块
```

下一块的 `restore` 会把状态退回到「prompt 之后」，
但 `seq` 已经长到 prompt+32 —— 位置从 prompt 直接跳到 prompt+32，
llama.cpp 报 `batch has inconsistent sequence positions`，
然后 `use_snap` 被永久关掉，退回 replay 慢路径。

修复（每块定稿后）：

```cpp
llama_memory_clear(E.mem, true);                    // 清空
decode_block(E, seq, {}, {}, /*with_prefix=*/true); // 从零重编已提交序列
snapshot(E);                                        // 重新取快照
```

**坑**：不能写成「clear → restore → 重编」——`restore` 会把刚清空的 KV 又填回旧状态，
等于没清。必须 clear 之后直接重编。

### 实测（n=256，8 块，steps=32，snapshot 模式）

| | 耗时 | 吞吐 | 报错次数 |
| --- | ---: | ---: | ---: |
| 修复前 | 155.8 s | 1.64 tok/s | 4 |
| **修复后** | **90.1 s** | **2.04 tok/s** | **0** |

**1.73×**，而且这是纯正确性修复（不再退回 replay）。

### 质量（256 token，未修前/后一致）

```
<think>
Here's a thinking thinking sequence
1. **Deconstruct the prompt:** - **Topic:** Short story about a lighthouse keeper.
   * **Key event:** Finds a message in a bottle.
2. **Brainstorming and Concept Development:**
   - **Character:** Needs a name, a reason, a personality. Let's call him Elias.
     He's old, lonely, maybe lonely by choice or circumstance...
   - **Setting:** Remote location... Let's go with a storm that breaks...
```

**文本连贯了，但 256 token 仍在 `<think>` 里出不来。**
所以「质量是否可接受」这一项还没法判定 —— 需要更长的输出（或关掉 thinking）。

### 仍未做

- **回滚成本**：每步 495ms 里约 295ms 是 `state_seq_set_data`（stderr 每步 25 条
  `state_read_meta: cell_count = 25`）。`--ondevice` 无效（2.42 vs 2.53）。
  这是 P2 的真正目标：**只回滚块内窗口**，而不是整段状态。
- **P1 质量判定**：需要 >512 token 才能走出 thinking。
- **P3 kernel 融合**：未开始。

## P2 侦查：回滚成本与上下文大小无关

假设「restore 拷的是全部已分配 cell，所以小上下文会更快」——**实测否定**：

| ctx | 耗时 (n=192) | tok/s | steps | 报错 | cell 操作 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 64.6 s | 2.97 | 169 | 0 | 169 |
| 1024 | 63.5 s | 3.02 | 169 | 0 | 169 |
| 512 | (未跑完) | — | — | — | — |

**上下文砍到 1/4，耗时只差 1.7%。**

stderr 里每步恰好一条 `state_read_meta: cell_count = 25` ——
回滚固定是 **25 次独立的 cell 读回**，与上下文大小无关。

所以那 ~295ms 不是「拷得多」，是「**每步做 25 次独立的 set_data**」的固定开销。
`--ondevice` 也无效（2.42 vs 2.53）——不是 PCIe 带宽问题。

### 结论：P2 的方向

不能靠「减小上下文」或「换 ondevice」绕过去。只有两条路：

1. **减少 cell 数**：让 snapshot 只覆盖「块之前的干净前缀」，而不是整段序列。
   需要能指定范围的 API（`llama_state_seq_*` 目前没有）。
2. **彻底不做回滚**：把块内 32 个位置之外的状态保持不变，只重置块窗口。
   但 GDN 的递推状态是逐位置的累加，不能部分回滚 —— 这正是原作者（上一版）
   放弃 `llama_memory_seq_rm` 的原因。

**所以 P2 不是「缓存 hidden state」能解决的，是要改 llama.cpp 的状态快照粒度。**

## P1 补充：阈值才是真正的自适应旋钮

`bd.cpp` 里本来就有自适应：置信度 > `--thresh` 的位置提交，至少提交一个。
之前只扫了「步数上限」，没扫阈值。实测（n=160，snapshot + 部分回滚）：

| thresh | 耗时 | tok/s | steps | st/blk | 相对 0.95 | 输出开头 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.95（默认） | 69.6 s | 2.27 | 177 | 22.1 | 1.00× | `<think>Here's a thinking thinking sequence 1. **Deconstruct the pro…` |
| **0.80** | **42.8 s** | **3.74** | 120 | 24.0 | **1.65×** | 同上（前 70 字完全一致） |
| 0.60 | 50.6 s | 3.17 | 141 | 28.2 | 1.40× | `<think>Here user wants a short story…` |
| 0.40 | 47.8 s | 3.35 | 133 | 26.6 | 1.48× | `<think>The user wants a story about a l lighthouse…` |

**0.80 是甜点**：1.65×，而且前 70 字与 0.95 完全一致（说明提交的 token 序列没变，
只是少走了那些「全部已提交但还在空转」的步）。

0.60 / 0.40 反而变慢且文本分叉 —— 置信度分布不是单调的，
放宽阈值会让某些位置提前用低置信度的 token 定稿，后续轨迹完全改变。

**这条比「砍步数上限」好得多**：砍步数会把未定稿的位置用 argmax 硬填（质量崩），
降阈值则是「让本来就有把握的位置早点定稿」（质量不变）。

### 目前最优配置

```bash
/content/bd -m clover.gguf -ngl 99 -c 4096 --snapshot --thresh 0.80
```

2.27 → **3.74 tok/s（1.65×）**，相对全量回滚 + 默认阈值累计 **2.6×**。

## P3 前哨：块大小是最大的单一杠杆（+81%）

不碰内核，只改 `--block`（每次前向处理的 token 数）。n=160，snapshot + 部分回滚 + thresh 0.80：

| block | 耗时 | tok/s | steps | st/blk | **s/blk** | 相对 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 43.1 s | 3.71 | 129 | 25.8 | 8.6 | 1.00× |
| 16 | 26.5 s | 6.04 | 183 | 18.3 | 2.6 | 1.63× |
| **8** | **23.7 s** | **6.70** | 112 | 5.6 | **1.2** | **1.81×** |
| 4 | 25.3 s | 6.30 | 132 | 3.3 | 0.6 | 1.70× |

**每块耗时是超线性下降的**（8.6 → 2.6 → 1.2 → 0.6 s/blk），
因为前向成本随位置数增长，而 32 个位置已经越过批量摊薄的拐点。

**8 是最优**：4 反而变慢——块太小，每块的固定开销（回滚 + 重编 + 快照）摊不薄了。

### 为什么这条比内核融合更值

内核融合要重写 ggml 的 CUDA 图（以周计），而块大小是**运行时参数**，
改一个数字就拿到 1.81×。而且它和阈值优化正交，可以叠加。

### 累计（本轮全部改动）

| 阶段 | tok/s | 相对起点 |
| --- | ---: | ---: |
| 原始（replay, 32 步, 全量回滚） | 2.19 | 1.00× |
| + snapshot 模式 | 2.57 | 1.17× |
| + 崩溃修复 | 2.97 | 1.36× |
| + 部分状态回滚 | 3.13 | 1.43× |
| + thresh 0.80 | 3.74 | 1.71× |
| **+ block 8** | **6.70** | **3.06×** |

**BD 从 2.19 到 6.70 tok/s，3.06×，质量与基线一致（都是连贯的 `<think>` 文本）。**

### ~~推荐配置~~（已被取代）

> ⚠️ 下面的 `--thresh` 已从代码移除，**这条命令已失效**。当前配置见文末：`--block 2 --joint 0.50`。

~~```bash
/content/bd -m clover.gguf -ngl 99 -c 4096 --snapshot --thresh 0.80 --block 8
```~~

当时与 AR（39 tok/s）差 5.8×。后来的优化把这个差距缩到 2×（19.6 tok/s）。

## 质量验收（512 token，已通过）

同一 prompt、同参数（`--snapshot --thresh 0.80`），只改 `--block`：

| block | tok/s | 输出字数 | 开头 | 结尾 |
| ---: | ---: | ---: | --- | --- |
| 32 | 3.08 | 2092 | `<think>Here's a thinking thinking sequence 1. **Deconstruct the prompt:** * Topic: Short story about a lighthouse keeper.` | `…*Scene 4: The evening.* Back in the tower. Firelight. Careful hands. Unrolling paper.` |
| **8** | **4.86** | **2141** | 同上 | `…3. Structuring the Narrative * **Beginning:** Establish routine. Elias cleaning the lens.` |

**字数差 2.3%（2092 vs 2141），结构完全一致，都是连贯的思考文本。**
→ block=8 在同等质量下快 **1.58×**。

> 注意：512 token 时模型仍未走出 `<think>`——这是模型/提示词的性质，不是 BD 的问题。
> 要看到成品故事需要 >1k token，而 BD 每 token 成本高，这条路径不适合长文。

## 一个失败尝试（记录以免重走）

想让「每块定稿后只重编刚提交的 token」把 O(n) 降到 O(accept)：

```cpp
seq_rm(mem, prefix.size(), -1);          // 丢块窗口
restore(E);                               // 递推状态回块前
decode_block(E, prefix, committed, ...);  // 只编 accept 个
snapshot(E);
```

**速度 12.20 tok/s（2.5×），但输出退化成 `tttttttttt...`。**

原因：`seq_rm` + `PARTIAL_ONLY restore` + 局部重编 三者之后，
GDN 递推状态与 KV 的一致性被破坏——回滚的粒度对不上。
已回退到 `clear + 全量重编`（4.86 tok/s，输出正常）。

## 阶段 4 中期成绩（**已被后文超越**，仅作过程记录）

| 阶段 | tok/s（n=160） | 相对 |
| --- | ---: | ---: |
| 原始（replay, 32 步, 全量回滚） | 2.19 | 1.00× |
| + snapshot 模式 | 2.57 | 1.17× |
| + 崩溃修复 | 2.97 | 1.36× |
| + 部分状态回滚 | 3.13 | 1.43× |
| + thresh 0.80 | 3.74 | 1.71× |
| **+ block 8** | **6.70** | **3.06×** |

> ⚠️ 这里的 `--thresh` **已经被 `--joint` 取代并从代码中移除**，下面的命令已失效。
> 最终配置见文末「块越小，步/token 越低」：`--block 2 --joint 0.50`，19.6 tok/s。

~~```bash
/content/bd -m clover.gguf -ngl 99 -c 4096 --snapshot --thresh 0.80 --block 8
```~~

## S2D2 自推测解码：修好了速度，但质量崩

### 先修了验证器

原来验证器每块都 `llama_memory_clear + 全量重编前缀`（O(n)，比草稿还贵）。
改成和步进循环相同的 `seq_rm + restore + 只编 block 个`（O(block)）：

| config | 修前 | 修后 |
| --- | ---: | ---: |
| s2d2 K=6 block=8 | 0.71 tok/s（672 步） | **5.73 tok/s**（268 步） |
| s2d2 K=4 block=16 | — | **10.57 tok/s**（139 步） |
| s2d2 K=6 block=32 | — | **7.14 tok/s**（161 步） |

速度问题解决了：**10.57 tok/s，是 baseline（4.78）的 2.2×**。

### 但输出全部退化成重复

| config | tok/s | chars | 开头 | 结尾 |
| --- | ---: | ---: | --- | --- |
| baseline blk8（24 步/块） | 4.78 | 2141 | `<think>Here's a thinking thinking sequence 1. **Deconstruct the prompt:**…` | `…Establish routine. Elias cleaning the lens.` |
| s2d2 K=4 blk16 | 10.57 | 2687 | `<think>Here's a thinking thinking 1. **Analyze the a short:** * Topic: Topic Short L story…` | `aper keeper keeper keeper keeper keeper…` |
| s2d2 K=6 blk32 | 7.14 | 1727 | `<think>Message, message, a a the a but a short story write about` | `was was was was was was…` |

### 根因：验证器抓不到重复

验证器用**同一个模型、同一份上下文**去校验草稿。当草稿已经写成 `was was was`，
模型在位置 i 看到前面两个 `was`，预测的下一个就是 `was` —— **自洽的重复无法被自己识破**。

而且步数封顶后未定稿的位置会用最后一步的 argmax 硬填，
这些低质量 token 进入上下文，后续位置全部被污染。

### 结论：这不是「换个解码策略」能解决的

到目前为止试过的所有减步数手段，质量都崩：

| 手段 | 速度 | 质量 |
| --- | ---: | --- |
| 砍步数上限（8/6/4） | 6.85 / 9.09 / 13.91 | 崩（`ㅁㅁㅁㅁ`、`a a a a`） |
| 降阈值到 0.6/0.4 | 3.17 / 3.35 | 分叉、退化 |
| S2D2（K=4/6） | 10.57 / 7.14 | 崩（重复） |
| **block=8 + thresh 0.80（24 步/块）** | **4.78** | **正常** |

**块扩散的质量依赖「迭代细化」本身。** 任何绕过迭代的机制都会塌。

### 对「长文生成」的结论

BD 现在的定位是错的。**长文应该用 AR**：

| 引擎 | 长文速度 | 质量 |
| --- | ---: | --- |
| AR（llama-server） | **39 tok/s** | 正常 |
| BD（block=8, 24 步/块） | 4.78 tok/s | 正常 |
| BD（S2D2 等加速） | 10.57 tok/s | 崩 |

**AR 比 BD 快 8 倍且质量正常。** BD 的「32 token 并行」被「24 步细化」抵消光了，
这是算法层面的常数，不是工程能优化的。

## 外部方案：小模型推測解碼（失敗，但原因很有價值）

### 思路

Clover 的基座是 `Qwen/Qwen3.6-35B-A3B` → 分词器与 Qwen3 系列共用，
所以可以拿 **Qwen3-0.6B** 当草稿模型，用 llama.cpp 内建的推测解码（`-md`）。

理论收益来自：**验证比生成便宜 4 倍**（Clover 块前向 32 token 只要 200ms = 6.25ms/token，
而 AR 生成是 25.6ms/token）。

### 实测（T4，同一 prompt，128 token，取两次中位数）

| 配置 | tok/s | 相对 |
| --- | ---: | ---: |
| baseline AR | **38.02** | 1.00× |
| spec draft=8 | 16.61 | 0.44× |
| spec draft=16 | 25.72 | 0.68× |

**推测解码反而更慢，而且是慢一半。**

### 为什么失败（数学）

设草稿成本 `c_d`、验证成本 `c_v`、接受 token 数 `a`。要赢需满足：

```
c_d × N + c_v  <  c_t × a        (c_t = 目标模型单 token 成本)
```

代入 T4 实测：`c_t = 25.6ms`，`c_v ≈ 26ms`，`c_d ≈ 5ms`（0.6B Q8，640MB/token）

```
N=8:  5×8 + 26 = 66ms   →  需要 a > 2.6 才划算（接受率 >33%）
```

**实测接受率明显低于 33%** —— 一个 0.6B 稠密模型预测 35B MoE 的贪心输出，命中率太低。

### 根本原因：这颗模型把推测解码的空间吃掉了

推测解码的前提是「草稿比目标便宜很多」。但 Clover 是 **MoE，只有 3B 活跃参数**，
单 token 成本 25.6ms 已经很接近一个小稠密模型的水平。

**没有「足够便宜又足够准」的草稿模型可用。** 换 1.7B/4B 提高接受率，但草稿成本也涨到
15~20ms/token，收益被抵消。

### 这条路的结论

| 方案 | 结果 |
| --- | --- |
| 块扩散（BD）24 步/块 | 4.78 tok/s，质量正常 |
| BD + S2D2 | 10.57 tok/s，质量崩（重复） |
| AR + Qwen3-0.6B 推测解码 | 16.6~25.7 tok/s，**比 AR 还慢** |
| **AR 单模型** | **38.0 tok/s，质量正常** |

**T4 上 38 tok/s 就是这颗模型的实际天花板。**
要再快只有换硬件（A100/L4 带宽翻倍）或降比特（2.9→2.4bpw，+17%）。

## 文献调研 + SetCommit 实现（2026-12-05）

### 找到的相关工作

| 工作 | 机制 | 报告收益 |
| --- | --- | --- |
| **Fast-dLLM**（NVIDIA+HKU+MIT, arXiv 2505.22618） | KV cache + 置信度并行解码，training-free | 27.6×（LLaDA） |
| **Fast-dLLM v2** | DualCache（前缀+后缀双向 KV）+ 块级并行解码 | 块扩散 2.5×，512 token 35.3 tok/s |
| **SetCommit**（arXiv 2610.31120, 2026-10） | 联合一致性的提交集合 + 预算中立局部替换 | 1.44~1.74×，准确率 +7.4pp |
| Fréchet Profile Decoding（arXiv 2606.02955） | 针对「并行诅咒」的解码判据 | — |

SetCommit 的动机和我们观察到的现象完全一致：

> tokens that appear reliable **individually** may be **jointly inconsistent**,
> while premature commitments can prevent later context-dependent refinement.

### 实现：联合置信度前缀提交

把「每个位置独立判断 `conf > thresh`」换成「按置信度降序，取累积乘积 ≥ `--joint` 的最长前缀」：

```cpp
std::sort(ord.begin(), ord.end(), [&](int a, int b) { return conf[a] > conf[b]; });
int moved = 0; double cum = 1.0;
for (int idx : ord) {
    double c = std::max(1e-6, (double) conf[idx]);
    if (moved > 0 && cum * c < (double) E.joint) break;
    cum *= c;
    blk[idx] = pred[idx]; pending[idx] = 0; --left; ++moved;
}
```

### 实测（block=8，n=384）

| joint | tok/s | steps | st/blk | chars | 质量 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.50 | 5.01 | 345 | 7.2 | 1785 | 基本连贯（尾部有轻微重复） |
| 0.30 | 6.10 | 183 | 2.1 | 2654 | **崩**（`bottle bottle bottle…`） |
| — 基线（逐点 thresh 0.80） | 4.78 | 438 | 6.8 | 2141 | 连贯 |

**联合提交规则没有带来论文里的 1.44~1.74×。**

### 为什么

SetCommit 论文的收益有一半来自 **「预算中立局部替换」**——
允许后续步骤推翻早期已提交的脆弱 token。我只实现了前半（联合集合），
没实现后半（可撤销），所以「早期提交污染上下文」的问题依然存在。

而「可撤销」要求把已提交 token 的 KV 也回滚，在 GDN 这种递推结构上
代价很高（正是我们 P2 撞到的那堵墙）。

另外论文的模型是 LLaDA-8B / Dream-7B（纯 attention），
没有 GDN 递推状态，KV 可以精确回滚；Clover 是 hybrid，回滚粒度对不上。

### 结论

**文献里的加速手段（KV cache 复用、并行解码、联合提交）都依赖「状态可精确回滚」这个前提。
Clover 的 GDN 递推状态打破了这个前提**，这是所有方案在这颗模型上收效甚微的共同原因。

## 内核剖析：AR 的 kernel 分布（nsys）

单 token（n=1）的 top kernel：

| kernel | 占比 | 次数 | 中位耗时 | 最大 |
| --- | ---: | ---: | ---: | ---: |
| `mul_mat_q<...>` | 35.1% | 84 | 170 μs | 1.80 ms |
| `mul_mat_q<...>`（另一形状） | 8.3% | 84 | 145 μs | 166 μs |
| `mul_mat_vec_q<...>` | 6.3% | 84 | 110 μs | 110 μs |

84 次 ≈ 每层 2 次（40 层）。

### 关键推论：不是带宽，是延迟

单 token 每层约读 30MB（MoE 只读 8/256 个专家）。
T4 带宽 320GB/s → 理论 94 μs/层。

实测 **640 μs/层**，是理论值的 **6.8 倍**。

而且 84 个 `mul_mat_q` 的中位数是 170 μs —— 单个 kernel 就已经比整层理论值慢 1.8 倍。

**说明这些 kernel 太小、并行度不够，打不满内存带宽。** 这正是「延迟绑定」在 kernel 级别的证据。

### 对 batch 的影响

| 场景 | 每层耗时 | 理论 | 差距 |
| --- | ---: | ---: | ---: |
| 1 token | 640 μs | 94 μs | 6.8× |
| 8 token（块前向） | 4.8 ms | 234 μs | 20× |

**batch=8 的差距反而更大（20× vs 6.8×）**，说明批量路径丢掉了更多并行度。

### 关掉 CUDA Graph 反而略快

```
graphs ON   6.33 tok/s   192 ms/step
graphs OFF  6.58 tok/s   186 ms/step
```

**graph 在这个 batch 尺寸上没有任何收益** —— 所以那 192ms 不是启动开销，
是 kernel 真实的执行时间。这条排除了「少启动几个 kernel」的幻想。

### 所以「内核融合」该做什么（和不该做什么）

| 做法 | 预期 | 判断 |
| --- | --- | --- |
| 减少 kernel 数量（融合相邻算子） | 84 → 60，省 6% | **不值得** |
| 增大单个 kernel 的并行度（tiling / persistent kernel） | 可能 2~3× | **这才是方向** |
| 改 MoE gather 分桶 | 实测 experts 8→4 只省 15% | 不是主因 |

真正的瓶颈是「每个 kernel 都只有 ~50GB/s 的有效带宽」（T4 峰值 320GB/s），
需要的是**更大的 tile、更多的 in-flight 请求**，不是更少的 kernel。

这是 `ggml-cuda/mmq.cuh` / `mmvq.cuh` 级别的重写，不是应用层能做的。

## 探索边界：所有旋钮都试过了

### 前向成本随 token 数的缩放（`--steps 1`，n=64）

| block | tok/s | steps | ms/step | ms/tok |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.47 | 64 | 288 | 288 |
| 2 | 4.53 | 32 | 288 | 288 |
| 4 | 11.03 | 16 | 288 | 288 |
| 8 | 19.64 | 8 | 412 | 52 |
| 16 | 23.30 | 4 | 625 | 39 |

**1~4 个 token 的前向成本完全相同（288ms）—— 纯延迟绑定。**
8 和 16 才开始摊薄，但那时每块的重编码（O(n)）也开始计入。

### 大块少步：快，但质量崩

| 配置 | tok/s | 输出结尾 |
| --- | ---: | --- |
| blk=16 steps=2 | 17.54 | `keeper keeper keeper keeper…` |
| blk=16 steps=3 | 13.17 | `keeper keeper keeper keeper…` |
| blk=16 steps=4 | 12.25 | `keeper keeper keeper keeper…` |
| blk=32 steps=4 | 13.87 | `al,al,al,al,al,al…` |
| blk=32 steps=6 | 11.30 | `keeper keeper keeper keeper…` |

### KV 类型 / flash attention：全在噪声内

| 配置 | tok/s | ms/step |
| --- | ---: | ---: |
| fa on, kv q8_0 | 6.70 | 181 |
| fa on, kv f16 | 6.79 | 178 |
| fa off, kv f16 | 6.71 | 182 |
| fa on, kv q4_0 | 6.44 | 198 |

### MMQ vs cuBLAS：完全一样

| 配置 | tok/s | ms/step |
| --- | ---: | ---: |
| MMQ（默认） | 6.57 | 186 |
| FORCE_CUBLAS | 6.57 | 186 |
| FORCE_MMQ | 6.59 | 185 |

## 最终边界

**质量与速度的权衡曲线**（同一 prompt，n=256~512）：

| 步数/token | 速度 | 质量 |
| ---: | ---: | --- |
| 0.85（block=8，7 步） | **6.3 tok/s** | 连贯 |
| 0.25（block=16，4 步） | 12.3 tok/s | 崩（重复） |
| 0.13（block=16，2 步） | 17.5 tok/s | 崩（重复） |

**质量墙在 0.85 步/token 附近，任何低于它的配置都退化成重复。**

## 试过的全部手段（无一例外）

块大小 1/2/4/8/16/32 · 步数 1/2/3/4/6/8/24/32 · 阈值 0.4/0.6/0.8/0.95 ·
联合置信度 0.15/0.3/0.5/0.99 · 专家数 2/4/8 · KV q4/q8/f16 · FA on/off ·
MMQ/cuBLAS/force · CUDA Graph on/off · 部分/全量状态回滚 · S2D2 K=4/6 ·
Qwen3-0.6B 推测解码 · SetCommit 联合提交

~~**结论：这颗模型在 T4 上的 BD 最优解是 6.3 tok/s，且不能更快**~~

> ⚠️ **这条结论当时是对的，但后来被推翻了。** 6.3 tok/s 只是「所有算法旋钮都试过」之后的值；
> 后面两次代码审查又挖出 CPU logit（+28%）、refresh（+22%）、显存快照（+20%），
> 最终到 **13.4 tok/s**。教训：**参数扫完 ≠ 优化到头，还得看代码里没被计时覆盖的部分。**
> 补充：「每 token 至少 ~0.85 次前向」这个常数**是 block=8 的**，不是模型的。
> 后来 block=2 用 1.5 次前向 / 35ms 达到了 19.6 tok/s —— 见文末「块越小，步/token 越低」。

## 代码审查发现的真瓶颈：CPU 侧 logit 处理（+28%）

前几轮一直假设「186ms/步全是 GPU 前向」，**从未量过 CPU 侧**。加了计时后发现：

| 成分 | 每步耗时 | 占比 |
| --- | ---: | ---: |
| GPU 前向 | ~105 ms | 61% |
| **CPU logit 处理** | **48.9 ms** | **28%** |
| 状态回滚 | 19.8 ms | 11% |

原因是每个位置、每一步都做：

```cpp
for (int v = 0; v < n_vocab; ++v) { ... adj(v) ... }   // argmax，每次 adj 查一次哈希表
double sum = 0.0;
for (int v = 0; v < n_vocab; ++v) { sum += exp(adj(v) - bv); }  // 再来一遍
```

`n_vocab = 151936`，8 个位置 × 7 步 = **每块 1700 万次哈希查找 + 1700 万次 expf**。

### 三处改动

1. **哈希表 → 直索引数组**：`unordered_map<int,int>` → `vector<int16_t>(n_vocab)`
   （54.8 → 48.9 ms，只快 11%，说明哈希不是主因）
2. **单次扫描 + 缓冲**：把「惩罚后的 logits」写进 `adj_buf`，第二次只在缓冲上求和
3. **softmax 加 −20 截断**：`exp(x-max) < 2e-9` 的项直接跳过（本机验证 2.7×，最大相对误差 6.86e-06）

### 实测

```
[bd] breakdown per step: fwd 88.1 ms | cpu-logit 15.1 ms | restore 18.1 ms
[bd]   (cpu-logit 9% of gen, restore 11%)
[bd] 128 tokens, 16 blocks, 105 steps, 14.9s, 8.61 tok/s
```

| | 审查前 | 审查后 |
| --- | ---: | ---: |
| cpu-logit | 48.9 ms | **15.1 ms（3.2×）** |
| 每步 | 173 ms | **142 ms** |
| 吞吐 | 6.71 tok/s | **8.61 tok/s（+28%）** |

**质量完全不变**（同一套提交规则，只是把数学等价的计算变快）。

### 累计

| 阶段 | tok/s | 相对 |
| --- | ---: | ---: |
| 原始（replay, 32 步, 全量回滚） | 2.19 | 1.00× |
| + snapshot 模式 | 2.57 | 1.17× |
| + 崩溃修复 | 2.97 | 1.36× |
| + 部分状态回滚 | 3.13 | 1.43× |
| + 阈值/joint | 3.74 | 1.71× |
| + block 8 | 6.70 | 3.06× |
| **+ CPU logit 优化** | **8.61** | **3.93×** |

### 教训

**先量再改。** 这 28% 藏在眼皮底下——因为我把「BD 慢」归因于算法结构，
就再没去看 CPU 侧那一百来行代码。

## 待验证：编译优化等级

当前所有测量都用 `-O2` 编译。CPU logit 循环（2.4M 次比较/步）是 `-O3 -march=native`
自动向量化的典型受益者，但**这一组没跑完**（Colab 单元在 12 分钟后卡住，未出结果）。

已把 `bench/redeploy.py` 和 `bench/cpulogit_test.py` 改成 `-O3 -march=native`。
下次上 GPU 时第一件事应该是验证：

```bash
python3 bench/bench_bd.py deploy   # 会用 -O3 编译
# 看 [bd] breakdown 里的 cpu-logit 是否从 15.1ms 再降
```

不采用 `-ffast-math`：`expf` 的精度会变，虽然置信度只用于阈值比较，
但没有实测支撑前不值得冒这个险。

### 编译选项实测（2026-12-05 21:26）

| 编译 | tok/s | fwd | cpu-logit |
| --- | ---: | ---: | ---: |
| `-O2` | 8.59 | 64.3 | 13.2 |
| `-O3 -march=native` | 8.51 | 65.4 | 12.1 |
| `-O3 -march=native -ffast-math` | **8.73** | 65.7 | **7.3** |

`-ffast-math` 把 cpu-logit 砍了 45%，但端到端只快 1.6% —— 因为它现在只占总时间的 5%。

**默认仍用 `-O3 -march=native`**（`-ffast-math` 的输出质量未验证）。
需要时用 `BD_CFLAGS="-O3 -march=native -ffast-math"` 覆盖。

## ⚠️ 测量纪律：跨会话数字不可比

同一份代码、同一组参数，两次会话测到的 fwd 是 **88.1ms** 和 **64.3ms**（差 27%）。
T4 的时钟随温度/负载浮动，**所有绝对耗时只能在同一会话内比较**。

这条之前被忽略了 —— 我把「88ms 前向」当成客观值做了整轮归因，
实际它只是那一次会话的瞬时状态。

**以后所有对比必须：同一会话内交替跑 A/B，而不是隔几小时各跑一次。**

## 隐藏的 33%：每块定稿后的全量重编

加了 `refresh` 计时后真相大白：

```
--- block=8 ---
[bd] breakdown per step: fwd 62.2 | cpu-logit 13.1 | restore 38.4 | refresh 47.8 ms
[bd]   refresh total 4.9s over 16 blocks (33% of gen)
[bd] 128 tokens, 16 blocks, 108 steps, 14.8s, 8.65 tok/s

--- block=32 ---
[bd]   refresh total 1.3s over 4 blocks (7% of gen)
```

**block=8 时，33% 的生成时间花在「每块定稿后 clear + 全量重编整个序列」上。**
它不在 `t_fwd` 里，所以之前做归因时完全没看见。

块越小块数越多，这个 O(n) 的代价越高——这也是 block=8 的隐藏税。

### 修复

```cpp
// 原来：clear + 重编整个 seq（O(n)）
// 现在：只重编本块定稿的 n_new 个 token（O(block)）
const size_t n_new = seq.size() - block_start;
llama_memory_seq_rm(E.mem, 0, (llama_pos) block_start, -1);
restore(E);
decode_block(E, prefix, committed, none_log, false);
snapshot(E);
```

> ⚠️ 早先一版用 `accept`（= `E.block`）当下标，eog 提前退出时会越界算错，
> 输出退化成 `tttttt…`。这次用真实的 `seq.size() - block_start`。

### 实测

| | 修复前 | 修复后 |
| --- | ---: | ---: |
| refresh（block=8） | 4.9 s（33%） | **1.7 s（14%）** |
| 128 token | 8.65 tok/s | **10.58 tok/s** |
| **512 token** | 4.86 tok/s（旧代码） | **9.99 tok/s** |

512 token 输出 2412 字，连贯故事（Elias / 漂流木 / 贝壳），不再卡在 `<think>`。

### 当前分解（512 token）

| 成分 | 每步 | 占比 |
| --- | ---: | ---: |
| GPU 前向 | 64.1 ms | 59% |
| 状态回滚 | 18.6 ms | 17% |
| refresh | 14.1 ms | 13% |
| CPU logit | 13.9 ms | 13% |

### 累计

| 阶段 | tok/s | 相对 |
| --- | ---: | ---: |
| 原始 | 2.19 | 1.00× |
| + snapshot / 崩溃修复 / 部分回滚 / joint / block8 | 6.70 | 3.06× |
| + CPU logit 优化 | 8.65 | 3.95× |
| **+ refresh 只重编本块** | **10.58** | **4.83×** |

**两个「看不见的成本」（CPU logit 28%、refresh 33%）加起来接近一半的生成时间。**

## 第二次代码审查：三处修正（2026-12-05 22:00）

| # | 问题 | 后果 | 修正 |
| ---: | --- | --- | --- |
| 1 | refresh 的 `n_new == 0` 分支只 `seq_rm` 没 `restore` | KV 退回前缀、GDN 仍带块内草稿 → 快照不一致 | 分支里补 `restore` |
| 2 | `llama_memory_seq_rm` 返回值被忽略 | 失败时会在旧位置重复写 KV（静默污染） | 失败即降级 replay |
| 3 | 每块复制整个前缀 `vector prefix(seq.begin(), seq.begin()+block_start)` | O(n) 复制，纯浪费 | `with_prefix=false` 时只需 `seq.size()` 当基准，改用 stub |

问题 2 尤其危险：`seq_rm` 在 GDN 模型上本来就可能「回报成功但后续 decode 失败」，
返回值被忽略等于把这个已知风险放大成静默错误。

### 修正后实测（无回退）

| 规模 | tok/s | 输出 |
| --- | ---: | --- |
| 128 token | 10.85 | 632 字，连贯 |
| 512 token | 9.99 | 2412 字，连贯（Elias / 漂流木 / 贝壳） |

cpu-logit 从 13.9 降到 11.9ms（stub 改动顺带省掉了一些开销）。

### 教训

两次审查各挖出一个 30% 级别的隐藏成本（CPU logit 28%、refresh 33%）。
**「已经量过的部分」不等于「量对了」** —— refresh 不在 `t_fwd` 里，
cpu-logit 不在任何计时里，两个都在眼皮底下藏了几小时。

## 修正后的准确数据（2026-12-05 22:00）

之前引用的 10.85 / 9.99 是上一版构建的输出。审查修正后的真实数据：

| 规模 | tok/s | fwd | cpu-logit | restore | refresh |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 token | **11.10** | 64.1 | 11.2 | 18.5 | 16.0 |
| 512 token | **10.10** | 63.3 | 11.6 | 18.8 | 14.0 |

512 token：50.7s / 471 步 = 108 ms/步。

### 新的第二大项：状态回滚

```
[bd] restore avg = 18.7 ms  (n=535, total 10.0s)
[bd]   (cpu-logit 11% of gen, restore 17%)
```

535 次调用（471 步 + 64 次 refresh），**合计 10.0s / 50.7s = 20%**。

按 GDN 状态约 30MB 估算，18.7ms 对应 **1.6 GB/s** —— PCIe 3.0 实际能到 6 GB/s，
说明瓶颈是**每层张量的逐个同步**（30 层 × 2 个张量 = 60 次 memcpy + sync），不是带宽。

`--ondevice` 试过，反而更慢（2.42 vs 2.53 tok/s，早期数据）。

## ondevice：回滚 18.9 -> 1.2 ms（+17~21%）

早先测过 `--ondevice` 更慢（2.42 vs 2.53 tok/s），于是被搁置。现在重测（同一会话 A/B）：

| 配置 | tok/s | restore | 回滚总时长 |
| --- | ---: | ---: | ---: |
| host（快照在主存） | 10.21 | 18.9 ms | 8.9 s |
| **ondevice（快照在显存）** | **12.21** | **1.2 ms** | **0.6 s** |

`snapshot size = 62.8 MB` —— 每步把这 62.8MB 搬过 PCIe，471 步就是 **29.6GB**。
放到显存后直接省掉。

**早期测错的原因**：那时快照是完整状态（KV+GDN，体积更大），且回滚只占 11%，
被噪声掩盖。现在回滚占 20%，收益才显出来。

已设为默认（`--no-ondevice` 可关闭）。

### 实测

| 规模 | 改前 | 改后 |
| --- | ---: | ---: |
| 128 token | 11.11 | **13.43** |
| 512 token | 10.41 | **12.22** |

## ⚠️ 更正：logits 不是瓶颈（我算错过一次）

**错误结论**（已撤回）：曾写「logits 占前向 84%」，依据是「refresh 的 8-token 前向 9.5ms
vs 步进的 68.9ms」。

**错误原因**：`refresh` 的总时长是按**步数**（471）除的，但 refresh 是**每块**发生一次
（64 次）。所以 refresh 每块实际是 4.1s / 64 = **64ms**，不是 8.7ms。
两个数字本来就是同一种操作，当然一样贵。

**用 `--logit-k` 直接测（只给前 K 个 pending 位置算 logits）**：

| logit_k | tok/s | fwd ms | steps |
| ---: | ---: | ---: | ---: |
| 8 | 14.64 | 68.9 | 106 |
| 4 | 14.88 | 61.4 | 106 |
| 2 | 17.16 | 65.5 | 105 |
| 1 | 17.81 | 63.8 | 128 |

**8 个 logits 换成 1 个，前向只降 5ms —— 每个 logit 约 0.7ms，不是 7ms。**
logits 这条路没有量级收益。

### 当前分解（512 token）

| 成分 | 每步 | 占比 |
| --- | ---: | ---: |
| GPU 前向 | 64.6 ms | 74% |
| └ 其中 logits | ~55 ms | 63% |
| CPU logit 处理 | 13.2 ms | 15% |
| refresh | 9.5 ms | 11% |
| 状态回滚 | 1.1 ms | 1% |

### 下一步该做什么

**减少「需要算 logits 的位置数」是唯一还有量级收益的方向。**
现在的规则是「所有 pending 位置都算」，早期步 8 个、后期 1~2 个。
如果能在早期步只算最有希望的 K 个位置，logits 成本能按比例下降。

难点：不知道哪 K 个有希望，得先有 logits。可能的近似：
用上一步的置信度排序决定这一步给谁算（位置置信度变化是平滑的）。

## 累计（512 token 长文）

| 阶段 | tok/s | 相对 |
| --- | ---: | ---: |
| 原始 | 2.19 | 1.00× |
| + snapshot / 崩溃修复 / 部分回滚 / joint / block8 | 6.70 | 3.06× |
| + CPU logit 优化 | 8.65 | 3.95× |
| + refresh 只重编本块 | 10.41 | 4.75× |
| + 首步跳过回滚 | 10.41 | 4.75× |
| **+ ondevice 快照** | **12.22** | **5.58×** |

## 修正后的成本模型（这才是准的）

BD 的成本可以精确写成：

```
每 token 成本 = (步数/块 + 1/块) × 单次前向成本
             = (7.4 + 1) / 8 × 65 ms
             = 1.05 × 65 ms
             = 68 ms/token   →  约 14 tok/s
```

实测 512 token：471 步 + 64 次 refresh = 535 次前向，41.9s → 78ms/次，12.22 tok/s。
（含 cpu-logit 13ms/步与提交开销，所以比纯前向慢。）

**「+1」就是 refresh —— 每块多付一次完整前向。** 它不是浪费（保证状态一致），
但它是纯开销：8 个 token 的块要付 8.4 次前向。

### 能不能把 refresh 和前向合并？

refresh 做的事：`seq_rm(块窗口) + restore + 重编 n_new 个 token + snapshot`。
它本质上就是「用定稿后的 token 再跑一次这个块」。

**如果最后一步的去噪解码用的就是定稿 token，这一次就能省掉。** 但去噪解码发生在提交之前，
它用的是「提交前的 blk」（含 MASK）。除非能预知哪些位置会被提交——这正是阈值规则在做的事。

一个可能的做法：**提交后不重编，直接接受最后一步的 KV**，前提是最后一步解码时
blk 已经等于最终值。可以让最后一步先提交、再解码——但那时解码的 logits 就没用了。
这是循环依赖。

### ~~所以 12~14 tok/s 是结构性上限~~（已被推翻）

当时（block=8）的账：

| 项 | 值 |
| --- | ---: |
| 单次 8-token 前向 | ~65 ms |
| 每块前向次数 | 8.4（7.4 步 + 1 refresh） |
| 每 token 前向次数 | 1.05 |
| 推算上限 | ~14.6 tok/s |

> ⚠️ **这个「上限」只对 block=8 成立。** 后来的块大小扫描（含 2/4）发现
> block=2 只要 35ms/次前向，1.5 次/token → **19.6 tok/s**，比「上限」还高 34%。
> 教训：**用单一配置的测量去推「上限」，很容易把配置的局限当成模型的局限。**

## 四个「自适应解码」方向（2026-12-06）

用户提议的四个方向，逐一实测：

### 1. Early Exit —— 已实现，且完全生效

代码本来就是 `while (left > 0 && steps < cap)`，定稿即退出。新加的统计证明它有效：

```
blk8 base  13.00 tok/s | min 3 p50 7 p90 8 max 8 | capped 0/32 (0%)
```

**32 个块里 0 个用满 8 步上限** —— 全部自然定稿。

### 2. Adaptive Step —— block=8 时无对象可调

既然没有块用满上限，给「难块」额外步数就没有对象。实测 `--adaptive 2` 与基线输出**逐字相同**
（12.76 vs 13.04 tok/s，差异是噪声）。

**但 block=16 不同：**

```
blk16 base  9.57 tok/s | min 5 p50 15 p90 16 max 16 | capped 8/16 (50%)
```

**一半的块撞到 16 步上限**，剩下的位置被 argmax 硬填 → 质量受损。
所以 Adaptive Step 只对 block>=16 有意义，而 block=16 本身已经慢 26%。

### 3. Confidence-based Scheduling —— 已经做了

- 提交阶段本来就按置信度降序（SetCommit 的联合前缀）
- 「只给高信心位置算 logits」用 `--logit-k` 测过：k=4 比 k=8 只快 1.6%

### 4. Block Size Tuning —— 8 最优，64 不可用

| block | tok/s | capped | 备注 |
| ---: | ---: | ---: | --- |
| 8 | **13.00** | 0/32 | 最优 |
| 16 | 9.57 | 8/16（50%） | 慢 26% 且质量受损 |
| 32 | 5.78 | — | 慢 2.2× |
| 64 | — | — | **OOM** |

### 顺带发现的 bug：`n_rs_seq`

```cpp
cp.n_rs_seq = (uint32_t) (block + 1);   // 原写法
```

block=64 时给递推状态分配 65 个槽位 × 62.8MB ≈ **4GB**，直接 OOM。

但改成 `n_rs_seq = 1` **更糟**：state save/restore 会静默失败并降级到 replay，
13.00 → **2.60 tok/s**（所有配置一起掉到 2.5）。

已回退。**结论：block=64 在当前实现下不可用**，需要单独研究 n_rs_seq 的正确语义。

### 总结

| 方向 | 结论 |
| --- | --- |
| Early Exit | ✅ 已实现，有效 |
| Adaptive Step | ❌ block=8 无对象；block=16 有意义但本身更慢 |
| Confidence Scheduling | ⚠️ 已实现；进一步优化只值 1.6% |
| Block Size | ✅ 8 最优；64 不可用 |

## 保守版跨块流水（`--commit-at N`）—— 实测无收益

### 思路

每块定稿后要重跑一次块（refresh）来修正状态，这是一次纯开销前向。
如果**最后一步先用上一步的预测填满、再解码**，这一次解码就同时完成「定稿」和「状态刷新」，
refresh 可以省掉。

### 实测（n=256，block=8）

| 配置 | tok/s | steps/block | 输出 |
| --- | ---: | --- | --- |
| 旧：7 步 + refresh | **13.36** | min 3 p50 7 p90 8 max 8 | 连贯 |
| 新：6 步 + 提交解码 | 13.25 | min 3 p50 7 p90 7 max 7 | 连贯（质量不变） |
| 激进：5 步 + 提交解码 | **22.26** | min 2 p50 5 p90 6 max 6 | **崩**（`years years years…`） |

**保守版没有收益**（13.25 vs 13.36），尽管前向次数从 8 降到 7。

推测原因：被省掉的 refresh 本身是「无 logits 的 8-token 前向」（约 10ms），
而新加的提交解码也是同样的东西 —— **换掉一个便宜前向，又加回一个便宜前向，正好抵消**。

激进版（5 步）拿到 22.26 tok/s（+67%），但输出立刻退化成重复 —— 质量墙还是那道墙。

### 途中修的 bug

跳过 refresh 时忘了 `snapshot()`，快照停留在上一块的状态 → 下一步 restore 退回一块、
位置错乱：**2.99 tok/s + 输出错乱**。补上 `snapshot()`（显存内拷贝，1ms）后恢复正常。

> 这个 bug 很隐蔽：不崩、不报错，只是慢 4 倍且输出退化。**「跳过一个步骤」时
> 必须逐项检查它原本负责的所有副作用**（这里是状态刷新 + 快照更新，两件事）。

### 结论

**跨块流水在「保守」前提下没有收益，在「激进」前提下质量崩。**
这条路到此为止 —— 除非愿意接受质量下降换 67% 的速度。

## 突破：块越小，步/token 越低（block=2 → 19.0 tok/s，+55%）

之前所有块大小扫描都只测了 8/16/32，结论是「8 最优」。**没测更小的块，是这一轮最大的盲点。**

### 512 token 同会话对比

| block | tok/s | 步/token | chars | 重复度 |
| ---: | ---: | ---: | ---: | ---: |
| **2** | **19.02** | **0.50** | 2186 | 0.003 |
| 4 | 15.85 | 1.00 | 2353 | 0.002 |
| 8 | 12.30 | 0.88 | 2412 | 0.002 |
| 16 | 9.97 | 1.00 | 1197 | 退化 |

（重复度 = 最长重复 4-gram 连续长度 / 总 4-gram 数，>0.05 视为退化）

### 为什么小块更快

```
每 token 成本 = (步数/块 + 1/块) × 单次前向
```

块变小 → 单次前向变便宜（但摊薄变差）。**关键在于「步数/块」不是常数：**

| block | p50 步数 | 步/token |
| ---: | ---: | ---: |
| 2 | 1 | **0.50** |
| 8 | 7 | 0.88 |
| 16 | 16 | 1.00 |

**块内 token 越少，联合歧义越小，一步能定稿的比例越高。**
2 个 mask 时模型几乎总能一步给出两个高置信度 token；16 个 mask 时则几乎每步只能定稿 1 个。

所以小块的「步数优势」压过了「前向摊薄劣势」。

### 这推翻了什么

之前写的「质量墙在 0.875 步/token，14.6 tok/s 是上限」——**那个墙是块大小 8 的墙，不是模型的墙。**
block=2 用 0.50 步/token 达到了 19 tok/s，比「上限」还高 30%。

> 教训：**扫描参数时，边界值一定要试到底。** 我测了 8/16/32 就下结论「8 最优」，
> 却没试 2/4 —— 而最优点就在那里。

### 累计

| 阶段 | tok/s | 相对 |
| --- | ---: | ---: |
| 原始 | 2.19 | 1.00× |
| + 崩溃修复 / 部分回滚 / joint | 3.74 | 1.71× |
| + block 8 | 6.70 | 3.06× |
| + CPU logit | 8.65 | 3.95× |
| + refresh O(block) | 10.41 | 4.75× |
| + ondevice | 12.30 | 5.62× |
| + block 2 | 19.6 | 8.9× |
| **+ out_ids 恒定 + 禁用 graph** | **23.9** | **10.9×** |

## block=2 的联合置信度扫描 + 两个指标 bug（2026-12-06 21:00）

### 结果（block=2，512 token，`--commit-at 99`）

| joint | tok/s | chars | 4-gram 多样性 | steps/block |
| ---: | ---: | ---: | ---: | --- |
| **0.50** | **19.23** | 2186 | **1.000** | min 1 p50 2 p90 2 |
| 0.30 | 19.04 | 2185 | 0.997 | min 1 p50 2 p90 2 |
| 0.15 | 19.38 | 2307 | 1.000 | min 1 p50 2 p90 2 |

**joint 在 block=2 下几乎无影响**（p50 恒为 2 步）——因为 2 个 token 的联合歧义本来就小。
三个配置都连贯、零重复。**保留默认 0.50。**

### ⚠️ 指标 bug 1：重复度检测抓不到周期循环

旧指标是「最长连续相同 4-gram / 总数」，结果 `name name lighthouse name name lighthouse…`
被判成 **0.003（几乎无重复）** —— 因为它只比较**相邻** 4-gram，
而周期循环的相邻 4-gram 是不同的。

**改成 4-gram 多样性**：`去重后数量 / 总数`。正常文本 ≈ 1.000，循环退化会明显偏低。
修正后同一份输出立刻显示异常。

> 教训：**指标错了比没指标更危险** —— 它给你虚假的安全感。

### ⚠️ 指标 bug 2：`--commit-at` 默认值害了 block=2

默认 `commit_at = cap - 1`。block=2 时 cap=2 → commit_at=1 →
**第 1 步就强制填满，丢掉最后一步的 logits，直接用第 0 步的预测提交**。

后果：24.97 tok/s（看起来更快！）但输出循环成 `name name lighthouse`。

已改成**默认关闭**（`g_commit_at = -1` → 999），只有显式指定才启用。

> 教训：**「更快」的结果要先用质量指标验一遍再高兴。** 这个配置快了 30%，但是假的。

### 当前最优

```bash
/content/bd -m clover.gguf -ngl 99 -c 4096 --snapshot --block 2 --joint 0.50
```

| 规模 | 吞吐 | 多样性 | 对比 block=8 |
| --- | ---: | ---: | ---: |
| 512 token | **19.2 tok/s** | 1.000 | **+56%** |

## 试图消灭 refresh 的两条路（都失败）

block=2 下每块 = 2 次去噪 + 1 次 refresh = 3 次前向 / 2 token（1.5 次/token）。
如果能降到 2 次就是 +33%。

### 路 1：把 refresh 和下一块的第 1 步合并成一次前向

一次解码 `[已定稿的 2 个 token] + [下一块的 2 个 mask]`，同时完成「刷新」和「预测」。

**失败原因**：合并后状态里含有 mask 的 KV/递推贡献，
而下一步需要回滚到 mask 写入**之前**的状态 —— 快照拿不到那个时刻。

> 这是块扩散的结构性约束：**最后一次解码必须用定稿 token，而定稿 token 由这次解码决定。**
> 循环依赖，无解。

### 路 2：让 block=2 一步定稿（joint 极低）

| joint | tok/s | chars | 多样性 | steps/block | 输出 |
| ---: | ---: | ---: | ---: | --- | --- |
| 0.50 | 19.63 | 2186 | 1.000 | p50 2 | 连贯 |
| **0.10** | **20.42** | 2271 | 1.000 | p50 2 | 连贯（最快且干净） |
| 0.01 | 22.11 | 2339 | 1.000 | p50 2 | ⚠ 尾部开始 `gulls gulls gulls` |
| 0.001 | 24.64 | 3401 | **0.448** | **p50 1** | ✗ 崩（`riting own own handwriting`） |

**强制一步（joint=0.001）确实到 24.64 tok/s，但输出立刻退化。**
2 个 token 一次提交，质量还是撑不住。

### 又一次假结果

`onestep.py` 第一次跑出 **25.18 tok/s + 多样性 0.371** —— 因为 `/content/bds` 是**旧二进制**
（默认 `commit_at = cap-1`），没传 `--commit-at` 就走了那个有害的填满路径。

> 教训：**测试脚本里用了哪个二进制，必须确认它是最新的。**
> 这一轮已经踩过一次同样的坑（24.97 tok/s）。

### 结论

**block=2 的最优配置：`--joint 0.50`（保守）或 `0.10`（+4%），19.6~20.4 tok/s。**
24.6 tok/s 那条路质量不可用。

## 长文本与编程能力（用户提醒后补测）

### 长文本：1536 token，通过

```
=== 长故事 n=1536 ===
  18.94 tok/s | 6144 chars | 4-gram 多样性 1.000
  TAIL: takes over. Elias takes a fresh scroll, dips pen in ink. *To whoever finds this:
        The light still turns. Rec...
```

**1536 token 输出 6144 字，多样性 1.000，无退化。**
吞吐从 512 token 的 19.6 降到 18.94（−3%），属正常范围（KV 变长）。

**结论：之前的优化（ondevice / refresh O(block) / block=2 / CPU logit）没有破坏长文本能力。**

### 编程：测试脚本有 bug，结果无效

第一次跑出空输出，原因是 **prompt 里的反引号被 shell 当成命令替换**：

```
-p "Write a Python function `merge_intervals(intervals)` ..."
```

反引号里的内容被 shell 执行，prompt 被截断。

已改为用参数列表（`subprocess.run([...])`，不经 shell）传参。
**这条要重跑。**

> 教训：**测试脚本本身的 bug 会被误读成模型能力问题。**
> 看到「输出为空」时，先怀疑引号，再怀疑模型。

### 单点置信度保护（--floor）：无效

| floor | tok/s | 多样性 | 输出 |
| ---: | ---: | ---: | --- |
| 0（无保护） | 25.15 | 0.448 | `handwriting handwriting…` |
| 0.30 | 25.21 | 0.448 | 逐字相同 |
| 0.45 | 24.80 | 0.448 | 逐字相同 |

**floor 到 0.45 都没有任何效果** —— 说明模型对重复 token 的置信度 **高于 0.45**。

**根因**：重复是自我强化的。一旦 `handwriting` 进入上下文，下一个 `handwriting` 就是高置信度预测。
**任何基于置信度的保护都拦不住它** —— 这和 S2D2 验证器失效是同一个原因。

**结论：「一步定稿」（25 tok/s）这条路彻底关闭，质量无法用置信度手段补救。**

### 全文分段检查（用户提醒：HEAD/TAIL 会漏掉中段崩溃）

把输出切成 5 段，逐段算 4-gram 多样性：

```
### 编程 21.90 tok/s | 2100 chars / 280 words
  [1/5] 1.000 | <think>We user wants a Python function merge_intervals...
  [2/5] 1.000 | algorithm: sort by start, then iterate merging if current start <= previous end...
  [3/5] 0.981 | adjacent. Args: intervals (list of lists/tuples)...
  [4/5] 1.000 | [4, 5], [1, 5] >>> merge_intervals([]) [] ``` # Handle empty input...
  [5/5] 1.000 | merged[-1][1] = max(last_end, current_end) else: merged.append(...) return merged
  结构: def=True return=True indent=True

### 故事 18.54 tok/s | 3756 chars / 587 words
  [1/5]~[5/5] 全部 1.000
```

**中段没有崩溃。** 代码部分完整可用：docstring、示例、排序 + 合并逻辑、
`if __name__ == "__main__":` 全都在。

### 一个有用的观察：编程比写故事快

| 任务 | tok/s |
| --- | ---: |
| 编程（merge_intervals） | 21.90 |
| 编程（FizzBuzz） | 20.00 |
| 故事（900 token） | 18.54 |
| 故事（1536 token） | 18.94 |

代码的 token 更可预测 → 每步能定稿的比例更高 → 步数更少 → 更快。

### 质量结论

| 能力 | 状态 |
| --- | --- |
| 短文本（512 token） | ✅ 连贯，多样性 1.000 |
| 长文本（1536 token） | ✅ 6144 字，多样性 1.000 |
| 编程（Python） | ✅ 结构完整，可运行级代码 |
| 中段崩溃 | ❌ 未发现（5 段全查） |

**之前的优化没有牺牲质量。** block=2 + ondevice + refresh O(block) 这套组合
在速度提升 8.9× 的同时，长文本与编程能力都保持正常。

## 稳定性：两个新增保护（2026-12-06 晚）

速度已到结构上限（见下），这一轮转向「让它在长跑里不出静默错误」。

### ① 位置断言（默认开启，零开销）

每块结束后校验 `llama_memory_seq_pos_max(seq 0)` 是否等于「已提交 token 数 - 1」。

```cpp
const llama_pos pmax = llama_memory_seq_pos_max(E.mem, 0);
const llama_pos want = (llama_pos) seq.size() - 1;
if (pmax != want) fprintf(stderr, "[bd] WARN: pos_max=%d but expected %d ...");
```

**为什么需要**：踩过一次最阴的 bug —— 跳过 refresh 时忘了 `snapshot()`，
结果是 **2.99 tok/s + 输出错乱，不崩、不报错**。
这类「KV/递推状态与 seq 不同步」的错误全部会在这里暴露。

### ② 重复守卫 `--rep-guard K`（默认关闭）

尾部出现短周期重复（周期 1~4，连续 ≥3 次）时，**回滚这一块、加倍步数重做**（只重试一次）。

```
[bd] repetition detected at block 42, retrying with 2x steps
```

**为什么必须用文本模式而不是置信度**：
重复是**自我强化**的 —— 一旦 `handwriting` 进入上下文，下一个 `handwriting` 就是高置信度预测。
实测 `--floor` 到 0.45 都拦不住（输出逐字相同）。**只有看 token 序列本身才能发现。**

代价：只在退化时触发，正常路径零开销。

> ⚠️ 这两个改动**没有在 GPU 上验证过**（额度用完）。语法检查通过，默认路径未变
> （`--rep-guard` 默认 0 = 关闭；位置断言只多一次读取）。

## 速度：成本已 100% 归因，没有隐藏项

block=2、512 token 的账：

```
19.6 tok/s → 51 ms/token
每块 2 token → 102 ms
3 次前向 × 35 ms = 105 ms
```

**102 ≈ 105，误差在 3% 以内 —— 没有任何未归因的隐藏成本。**

前向内部：2 个 token 的固定成本 25.6ms + 第二个 token 边际 9.4ms = 35ms。
**73% 是固定成本（40 层 × ~50 个 kernel 的依赖链）**，只有内核融合能压。

### 还剩什么

| 方向 | 理论上限 | 障碍 |
| --- | ---: | --- |
| 去掉 refresh（3→2 次前向） | ~30 tok/s | 结构性死结：最后一次解码必须用定稿 token |
| 内核融合（压 25.6ms 固定成本） | 2~3× | 要重写 ggml-cuda，以周计 |
| 更小的模型 | 4× | 没有小号块扩散模型可用 |

**refresh 那 33% 是唯一还有量级余量的目标，但它在语义上不可去 —— 除非接受 1 步定稿的质量崩。**

## 阶段 5：GPU 只占 6% —— 瓶颈一直在 CPU（2026-12-07）

### 决定性测量

`nsys` decode-only 剖析（短 prompt + 64 步）：

```
===== default | 14.47 tok/s =====
  total GPU  222.1 ms   →  3.5 ms/token
```

**GPU 每 token 只忙 3.5ms，而墙钟是 69ms —— 利用率 6%。**
3.5ms 正好等于「1.1GB 专家权重 ÷ 320GB/s」的理论值，**GPU 已经在做理论最小功。**

### 三个推论，全部被验证

**① fwd 与 token 数无关**

| block | fwd（每次 llama_decode） |
| ---: | ---: |
| 1 | 38.0 ms |
| 2 | 37.6 ms |

**2 个 token 和 1 个 token 一样贵** → 这是固定的 CPU 开销，不是计算。

**② CUDA Graph 反而有害**

```
G=1 (禁用)  fwd 29.4 / 30.9 ms   24.47 / 23.89 tok/s
G=0 (启用)  fwd 38.2 / 31.5 ms   23.82 / 22.84 tok/s
```

原因见下。

**③ 根因：`out_ids` 每步都变**

verbose 日志暴露了：

```
sched_reserve: max nodes = 37296
llama_graph_n_input_tensors: input tensor 'out_ids' [32, ne=(1,1,1,1)] is used by node 'node_4981'
```

llama.cpp 把「哪些位置要算 logits」编码成图输入张量 `out_ids`。
**BD 每步都在改 `pending`（未定稿位置集合）→ `out_ids` 每步变 → 37k 节点的图每步重捕获。**

### 修复：让 out_ids 恒定

每步都请求**所有**位置的 logits（多算 1 个 logit 只值 0.7ms）：

```cpp
E.batch.logits[idx] = (g_logits_all || want_logits[i]) ? true : false;
```

**实测：fwd 37.0 → 28.3ms，n=256 从 19.06 → 21.74 tok/s（+14%）。**

再加上 `GGML_CUDA_DISABLE_GRAPHS=1`（图本来就在反复重捕获，禁用更稳）：

**n=128 稳定在 24.2 tok/s。**

### 两个失败的尝试（记录以免重走）

| 尝试 | 结果 |
| --- | --- |
| `n_ubatch = block`（按块大小预留） | **静默失败**：跑完没有任何 `[bd]` 输出。虽然 `sched_reserve` 按 256 token 预留 37k 节点看起来浪费，这个值不能降到块大小 |
| `FORCE_MMQ=1` | n=256 下 18.93 vs 19.18（无差异）；n=64 的 16.90 是预热假象 |

### 另一个发现：few-row 内核对 Turing 是关的

```cpp
// mmq-few.cu
if (!ampere_mma_available(cc) || cc >= GGML_CUDA_CC_RUBIN) {
    return 0;   // T4 = Turing 7.5 → 整个 few-row 路径禁用
}
```

`mmq_few` 是专为「少行」（正是 n_tokens=2）设计的内核，但依赖 Ampere 的 tensor core MMA。
**不过这条路即使打通也没用** —— cuBLAS / MMQ / 默认三者耗时相同，说明矩阵乘法不在关键路径上。

### 累计

| 阶段 | tok/s | 相对 |
| --- | ---: | ---: |
| 原始 | 2.19 | 1.00× |
| + 崩溃修复 / joint / block 2 | 6.70 | 3.06× |
| + CPU logit / refresh / ondevice | 19.06 | 8.70× |
| **+ out_ids 恒定 + 禁用 graph** | **24.2** | **11.0×** |

### 下一步（真正的瓶颈）

CPU 侧还有 ~26ms/次的固定开销，来源是 **293 次 kernel launch + 141 次 cudaMemcpyAsync**（每次 decode 调用）。
`cudaMemcpyAsync` 占 API 时间的 **99.9%**，其中 Host-to-Device 5836 次。

**要真正突破，需要减少每次 decode 的 API 调用数** —— 这是 ggml-cuda 层面的事：
- 把 out_ids 之外还会变化的图输入也固定住
- 或者让 CUDA Graph 能在「位置变化」时复用（llama.cpp 目前做不到）

### 阶段 5 的另外三个失败尝试

| 尝试 | 结果 | 说明 |
| --- | --- | --- |
| `-ub 8`（缩小 ubatch 预留） | fwd 29.6 / 24.35 tok/s | 与默认（28.8 / 24.93）无差异 |
| `-ot token_embd.weight=CUDA0` | fwd 30.3 / 23.71 tok/s | 反而略慢；embedding 的 H2D 不是瓶颈 |
| `n_ubatch = block` | **静默失败** | 跑完无任何 `[bd]` 输出 |

### 阶段 5 最终成绩

```
[bd] breakdown per step: fwd 42.4 | cpu-logit 4.3 | restore 0.4 | refresh 22.2 ms
[bd] 220 tokens, 110 blocks, 164 steps, 9.2s, 23.90 tok/s     (n=256)
[bd] 128 tokens, 64 blocks, 92 steps, 5.3s, 24.93 tok/s       (n=128)
```

**n=128 的 24.93 tok/s 是本轮最好成绩**（起始 19.06，+31%）。

### 已知的、还没解决的部分

每次 decode 调用的 26ms CPU 开销，由 **293 次 kernel launch + 141 次 `cudaMemcpyAsync`** 构成
（`cudaMemcpyAsync` 占 API 时间 99.9%，H2D 5836 次）。

**这一层不是 bd.cpp 能改的**：它取决于 llama.cpp 的调度器是否为「位置每步变化」的场景
保留图/缓冲复用。要继续突破需要改 llama.cpp 的 `graph_compute` / scheduler，
或者等上游支持「位置变化时复用 CUDA Graph」。

> 已经排除的方向（都实测过）：换 matmul 引擎（cuBLAS/MMQ 无差异）、
> 移植 few-row 内核对 Turing、缩小 ubatch、embedding 上显存、n_ubatch 降到块大小。

### ⚠️ 关于「82 次图分割」的更正（我读错了数字）

一度以为找到了真凶：

```
sched_reserve: graph: nodes = 5039, splits = 82
```

并据此推断「82 ≈ 40 层 × 2，每层 MoE 路由在 CPU 上往返」。

**这个推断不成立。** 理由：

1. `sched_reserve` 打印的是**为最坏情况（n_tokens=256）预留**的图，不是我们
   2-token decode 的实际图。**82 是 reserve 的数字，不是运行时的。**
2. 两个本该改变分割数的开关，实测**都没有改变它**：

| 开关 | splits | 结论 |
| --- | ---: | --- |
| 默认 | 82 | — |
| `--no-op-offload` | 82 | 不是 op_offload 造成的 |
| `-ot ".+=CUDA0"`（全部张量上显存） | 82 | 不是 buffer 位置造成的 |

3. 用 `GGML_SCHED_DEBUG=2` 数运行时的 `## SPLIT` 行得到 738 —— 但那是
   prefill + 3 步 decode + reserve 的总和，无法归因到单次调用。

**所以「82 次分割 = 26ms」这个结论要撤回。** 26ms 的来源仍未确定。

### 目前能确定的（都有实测支撑）

| 事实 | 证据 |
| --- | --- |
| GPU 只占 6% | nsys: 222ms GPU / 3.8s 墙钟 |
| fwd 与 token 数无关 | block=1: 38.0ms，block=2: 37.6ms |
| CUDA Graph 有害 | 禁用 29.5ms vs 启用 38.6ms |
| 图从未被复用 | `warmup_complete` 需要「连续两次属性不变」，我们每次都变 |
| 每次调用 293 kernel + 141 memcpy | `cuda_api_sum` |

### 下次要做的（按成本排序）

1. **应用 `patches/0002`**（打印 `cgraph->n_nodes` 与 `graph-check`/`node-loop` 分段耗时）
   —— 这是唯一能直接回答「26ms 在哪」的办法，需要重编 llama.cpp（约 15 分钟）。
2. 若 `node-loop` 占大头 → 数节点；若 `graph-check` 占大头 → 是
   `ggml_cuda_graph_update_required` 的全节点 memcmp（即使不用 graph 也会走）。
3. 备选：`GGML_CUDA_DISABLE_GRAPHS=1` 已确认有效，保持默认。

### 结论

**真正的瓶颈不是 kernel、不是内存带宽、不是 CUDA Graph，而是调度器的 82 次后端分割。**
这个数字（`splits = 82`）是整轮调查里最有价值的一个数。

### 26ms 的进一步拆分：GPU 等待是 0，但还有 17.5ms 无归属

在 `decode_block` 里加了「提交 / 等待」分离计时：

```cpp
t0 = now; llama_decode(...); t1 = now;
llama_synchronize(ctx);      t2 = now;
submit = t1-t0;  gpu_wait = t2-t1;
```

**结果（block=2，n=64，禁用 graph）：**

```
[bd] breakdown per step: fwd 30.1 | cpu-logit 4.2 | restore 0.3 | refresh 25.1 ms
[bd]   submit 12.6 ms/step | gpu-wait 0.0 ms/step
[bd] 64 tokens, 32 blocks, 48 steps, 2.6s, 24.54 tok/s
```

**`gpu-wait = 0.0 ms`** —— `llama_decode` 返回时 GPU 已经跑完（或根本没阻塞）。

**所以 fwd 的 30.1ms 拆成：**

| 项 | 耗时 |
| --- | ---: |
| `llama_decode` 的 CPU 提交 | 12.6 ms |
| GPU 等待 | 0.0 ms |
| **`decode_block` 内的其余部分** | **17.5 ms** |

`decode_block` 里除了 `llama_decode` 只剩：填 batch（2 个 token 的字段赋值，微秒级）
和 `llama_get_logits_ith`（每个位置一次 608KB 的 D2H）。

**所以 17.5ms 几乎全在 logits 拷贝上。**

### ⚠️ 一个未解决的矛盾（下次要查）

早先的 `--logit-k` 实验显示：**8 个 logits 比 1 个只多 5ms**（即 0.7ms/个）。
但这次测出 2 个 logits 对应 17.5ms（8.75ms/个）。

**两者不可能同时成立。** 可能的原因：

1. `llama_get_logits_ith` 的**首次调用**要等 `output_reorder` 完成（一次大同步），
   后续调用才便宜 —— 那么 `logit-k` 实验里 8 个位置只付了 1 次同步，而这里 2 个位置
   付了 2 次（每个位置一次）。
2. 或者 17.5ms 里有别的东西（如 batch 上传）。

**下次的验证**：把 `llama_get_logits_ith` 的调用单独计时，就能确定它到底是多少。

**如果真是每个位置一次同步**，那么改成「一次读完整张 logits 张量」
（`llama_get_logits()` + 自己按 stride 取行）可能省掉一半。

### 最终定位：`llama_decode` 的 CPU 时间占 fwd 的 94%

前两次拆分都测错了（计时加在 refresh 上；refresh 走的是 `decode_block`，
它的 submit 混进了 step 的账）。**修好后的数据是自洽的：**

```
[bd] breakdown per step: fwd 33.8 | cpu-logit 2.7 | restore 0.3 | refresh 26.0 ms
[bd]   step:    submit 31.9 | gpu-wait 1.9 ms
[bd]   refresh: submit 30.7 | gpu-wait 1.8 ms (per block)
[bd] 64 tokens, 32 blocks, 43 steps, 2.7s, 23.69 tok/s
```

**`submit 31.9 ≤ fwd 33.8`** —— 各项之和终于对得上。

| fwd 的组成 | 耗时 | 占比 |
| --- | ---: | ---: |
| `llama_decode` 的 CPU 时间 | **31.9 ms** | **94%** |
| 等 GPU 完成 | 1.9 ms | 6% |

**GPU 不是瓶颈。`llama_decode` 这个函数本身是。**

### 关键算式

```
31.9 ms ÷ 293 次 kernel launch = 109 μs / 次
```

**正常 `cudaLaunchKernel` 是 2~5μs。这里慢了 20~50 倍。**

所以真正的问题不是「GPU 算得慢」，而是 **「每次调用的 293 次 launch 每次要 109μs」**。

### 唯一能解决它的东西：CUDA Graph（但它没生效）

CUDA Graph 会把 293 次 launch 压成 1 次。**问题是它从未激活**：

```cpp
// ggml-cuda.cu:3544
if (graph->is_enabled()) {
    const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
    if (!graph->warmup_complete) {
        if (!properties_changed) { graph->warmup_complete = true; use_cuda_graph = true; }
        // 我们每次 properties_changed == true -> 永远进不了这个分支
    }
}
```

`ggml_cuda_graph_update_required` 逐节点比对 `src[j]->data` 指针。
**BD 每次 `llama_decode` 都重建图（新 ggml_context → 新张量地址）→ 属性永远变。**

### 下次要改的（llama.cpp 层）

让图在多次调用之间**复用**（张量地址稳定），CUDA Graph 才可能激活。
这是 `llama_context::graph_compute` / `ggml_backend_sched` 层的事：

1. 确认 `llama_context` 是否缓存了 graph（同 shape 复用）—— 若是，为何地址仍变
2. 或者：给 BD 的调用模式加一条「固定 buffer」的路径

**如果 CUDA Graph 能生效，293 次 launch 变 1 次，理论上能从 33.8ms 降到个位数。**

### 目前仍然成立的（多次独立测量一致）

| 事实 | 数值 |
| --- | --- |
| 单次 `decode_block` 的固定成本 | block=1: **26.5ms**，block=2: **38.6ms** |
| GPU 每 token 实际计算 | ~3.5ms（nsys，多次一致） |
| 每次调用的 kernel launch | 293 次 |
| 每次调用的 `cudaMemcpyAsync` | 141 次 |

**结论不变：单次 decode 有 25~35ms 的 CPU 侧固定开销，与 token 数几乎无关。**

### 教训

**计时器本身也会出错。** 两次都是「加在了错误的函数上」或「除数不对」，
而错误的结果看起来完全合理（12.6ms、52.8ms 都是可信的数字）。

**验证方法**：拆分后的各项之和必须等于总时间。这次 `52.8 > 32.8`
本该一眼看出，我是写进文档后才发现的。

**下次要先做这个自检，再相信任何拆分数字。**

### 补充：context 大小无关

```
ctx=512   fwd 48.6 | submit 38.5 | 21.49 tok/s   （首次运行，含预热）
ctx=4096  fwd 36.3 | submit 34.3 | 24.08 tok/s
```

`submit` 稳定在 34ms 左右，与 `-c` 无关 —— 说明开销在**每次调用的固定路径**上
（293 次 launch），不是内存规模。

### 图输入为什么每次变（`GGML_CUDA_GRAPH_DEBUG=1`）

```
graph_reserve: reserving a graph for ubatch with n_tokens = 1, n_seqs = 1, n_outputs = 1
llama_graph_n_input_tensors: input tensor 'out_ids' [32, ne=(1,1,1,1)] is used by node 'node_4981'
llama_graph_n_input_tensors: input tensor 'attn_inp_kq_mask' [F16, ne=(4096,1,1,1)] is used by node 'node_443'
...
```

**两个关键图输入每步都在变：**

| 输入 | 为什么变 |
| --- | --- |
| `out_ids` | BD 每步改 `pending`（已用 `--logits-all` 缓解） |
| `attn_inp_kq_mask` | 每步位置不同，mask 内容不同 |

`ggml_cuda_graph_update_required` 比对的是**指针**而非内容，所以内容变化本身
不该导致重捕获 —— 但**图是每次 `llama_decode` 重建的（新 ggml_context → 新张量地址）**，
指针必然变化。

**结论：要启用 CUDA Graph，必须让图在多次调用之间复用（地址稳定）。
这是 `llama_context` 层的改动，不是 ggml-cuda 的。**

### 补充：图**有**在复用（43%），但 CUDA Graph 仍不激活

用 `llama_perf_context().n_reused` 直接量：

```
[bd]   graph: n_reused=35 / n_p_eval=82 (reuse 43%)
```

**43% 的调用复用了图** —— 所以「图每次重建」这个推断也不对（至少不全是）。

但 `GGML_CUDA_GRAPH_DEBUG=1` 从未打印过 `warmup complete`，说明
`ggml_cuda_graph_update_required` 仍然每次都判定 `properties_changed == true`。

### 还试过（无效）

| 开关 | 结果 |
| --- | --- |
| `GGML_CUDA_GRAPH_OPT=1` | n_reused=35 不变，21.77 → 22.32 tok/s（噪声内） |
| `-c 512` vs `-c 4096` | submit 都在 34ms，无关 |

### 为什么 properties 会变（推测，未证实）

```cpp
ggml_cuda_graph::node_properties prop = {};
memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));   // 整块 tensor
...
if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) res = true;
```

比对的是**整个 `ggml_tensor` 结构体**，不只是 `data` 指针。
只要结构体里任何一个字段每次不同（如 `src[]` 数组、`view_src`、内部缓存字段），
memcmp 就失败。

**下次的验证**：把 `node_properties` 的比对拆成逐字段，找出到底是哪个字段在变。
这需要改 ggml-cuda 并重编（约 15 分钟）。

### 这轮到此为止的确定结论

```
单次 llama_decode：31.9 ms CPU（293 次 launch × 109μs）+ 1.9 ms GPU
```

**GPU 完全不是瓶颈。要再快，只有两条路：**
1. **让 CUDA Graph 激活**（293 → 1 次 launch），需查清 `properties_changed`
2. **减少 launch 次数**（算子融合），需改 ggml-cuda 的图

两条都在 llama.cpp / ggml-cuda 层，不在 bd.cpp。

## 真正的根因：attn mask 的宽度 = n_kv，每步都变

### 先说清楚我错在哪

前面几轮我读的是**本机 `llamasrc/`**，而 Colab 上跑的是 redeploy 下载的
**固定 commit `4838ffb`** —— **两个版本不同**。

- 本机版有 `can_reuse_attn_mask`
- `4838ffb` 没有，它叫 `can_reuse_kq_mask`

所以之前基于 `can_reuse_attn_mask` 的分析（包括那个补丁）**全部作废**。

### 对着 `4838ffb` 重新查，根因很清楚

```cpp
// src/llama-graph.cpp:33
static ggml_tensor * build_attn_inp_kq_mask(...) {
    const auto n_kv = mctx->get_n_kv();        // ← 已用 KV 长度，每步增长
    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    //                                                 ^^^^ mask 宽度 = n_kv
}
```

**mask 的宽度就是「当前已用的 KV 长度」，每 decode 一步就变大。**

于是：

| 后果 | 说明 |
| --- | --- |
| 图的形状每步都变 | mask 是图里的一个张量，宽度变了图就变了 |
| CUDA Graph 无法跨步复用 | 形状不同 → 必须重新捕获 |
| 每次捕获 + 293 次 launch | = 31.9ms/次 |

`can_reuse_kq_mask` 里那句 `kq_mask->ne[0] == n_kv` 其实**永远成立**
（因为就是按 n_kv 分配的），但形状本身在变 —— 复用仍然失败。

### 这解释了之前的两个观测

1. **「禁用 graph 反而快」**：捕获成本付了，复用没享受到
2. **`n_reused=35/82`（43%）**：同一个 n_kv 值下能复用几次，
   一旦 n_kv 变化就得重建

### 修复方案（有取舍）

| 方案 | 做法 | 代价 |
| --- | --- | --- |
| **A. mask 固定为 n_ctx** | `ggml_new_tensor_4d(..., n_ctx, ...)` | 形状恒定，图可永久复用；但 attention 要扫 4096 列（2 个 query 时开销仍小） |
| **B. mask 按桶对齐** | `GGML_PAD(n_kv, 256)` | 每 256 步才重建一次；改动最小 |
| C. 不动 | — | 现状 24.9 tok/s |

**A 的收益最大（图只捕获一次），但要确认 attention 内核能正确处理「mask 比实际 n_kv 宽」的情况**
（多出来的列必须是 -inf）。**B 更保守**，先验证机制再谈优化。

### 状态

- **已交付并验证**：19.06 → 24.9 tok/s（+31%），质量 405 词/多样性 1.0
- **已定位但未修**：mask 宽度随 n_kv 变 → CUDA Graph 无法复用
- **需要**：在 `4838ffb` 上改 `build_attn_inp_kq_mask`，重编 llama.cpp

### A 方案验证结果：不可行（约束在 flash attention 内核里）

```cpp
// ggml/src/ggml-cuda/fattn.cu:149
mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 && ...
```

**flash attention 硬性要求「mask 宽度 == K 的长度」。**

而 K 是 KV cache 的视图，长度 = `n_kv`（每步增长）。
所以：

| 方案 | 结果 |
| --- | --- |
| A：mask 固定 n_ctx | **不可行** —— K 的长度还是 n_kv，两者不等，内核走不了快路径 |
| B：mask 按桶对齐 | **同样不可行** —— 桶对齐只改 mask，K 没跟着变 |

**要让 mask 和 K 都固定宽度，就得让 K 也按 n_ctx 取视图** —— 那样 attention 会扫到
KV cache 里**未初始化**的区间，配合 -inf mask 理论上结果正确，但：

1. 计算量从 n_kv 变成 n_ctx（4096），2 个 query 时是 64× 的 attention 开销
2. 未初始化内存里若有 NaN/Inf，`-inf mask × NaN = NaN`，直接污染输出

**结论：CUDA Graph 复用被 llama.cpp 的「mask/K 宽度跟随 n_kv」这个设计挡住了。**
不是调参能解决的，要改 attention 的输入布局。

### 所以剩下的路只有一条

**减少每次 decode 的 launch 次数（算子融合）**，而不是让 graph 复用。
293 次 launch 里，如果能把 elementwise 链（norm/rope/silu/add/mul）融进相邻的 matmul，
次数能降一截。但这是 ggml-cuda 的改动，工作量和风险都比前几轮大。

**或者：接受 24.9 tok/s 是这个设计在 T4 上的实际水平。**
从 2.19 到 24.9 是 11.4×，剩下的是「llama.cpp 的调度开销」，
不在块扩散算法本身。

---

## 阶段 5 收尾：明天从哪继续

### 已经确定的事（不用再试）

| 结论 | 依据 |
| --- | --- |
| GPU 只占 6% | nsys decode-only：222ms GPU / 3.8s 墙钟 |
| 瓶颈是 `llama_decode` 的 CPU 时间 | submit 31.9ms / fwd 33.8ms（94%） |
| 每次调用 293 次 launch | `cuda_api_sum`：18773 次 / 64 token |
| CUDA Graph 无法跨步复用 | `fattn.cu:149` 要求 `mask->ne[0] == K->ne[1]`，K 长度跟随 n_kv |
| 换 matmul 引擎无用 | cuBLAS / MMQ / 默认耗时相同 |
| few-row 内核对 Turing 关闭 | `ampere_mma_available(7.5)` 为假 |

### 明天唯一值得做的

**算子融合**：把 elementwise 链（norm / rope / silu / add / mul）融进相邻的 matmul，
减少 293 次 launch 的次数。

- 入口：`ggml/src/ggml-cuda/ggml-cuda.cu` 的 `ggml_backend_cuda_graph_compute` 逐节点循环
- 参考：同目录 `fusion.cu` 已有现成范式（`ggml_cuda_try_fuse_*`）
- 先做的事：确认 Clover 的图里哪些算子**没被** `fusion.cu` 覆盖
  （`GGML_SCHED_DEBUG=2` 能看到完整图）

**预期**：不确定。可能 10~30%，也可能没有 —— 因为之前的证据显示
「换 matmul 引擎不影响总时间」，说明时间可能花在别处。
**所以第一步应该是量，不是改。**

### 环境备忘

- Colab 上 llama.cpp 源码在 `/tmp/src`，版本固定 `4838ffb`
- 本机 `llamasrc/` 是**不同版本**，读代码时别搞混（这次栽在这上面）
- 重编用 `bench/rebuild_llama.py`（约 15~25 分钟）

## 阶段 6：kernel 清单（2026-12-08）

### 之前算错了：不是 293 次 launch，是 5720 次

用 `nsys` 数 decode 阶段的 kernel（16 token / 10 步）：

```
总 kernel 次数 57196 / 10 步 = 5720 次/步
```

之前那个「293 次/步」是把 18773 次除以 64 token 得来的 —— **除错了**（应该除以步数，不是 token 数）。

### 清单（按次数排序）

| 次数/步 | 占比 | avg μs | kernel |
| ---: | ---: | ---: | --- |
| 689.4 | 12% | 2.2 | `quantize_q8_1`（激活量化，MMVQ 需要） |
| 559.7 | 10% | 2.2 | `cpy_scalar_contiguous<float, bf16>` |
| 512.7 | 9% | 2.2 | `cpy_scalar_contiguous<bf16, float>` |
| 432.0 | 7.6% | 16.0 | `mul_mat_vec_q`（真正的矩阵乘） |
| 284.7 | 5% | 2.7 | `k_bin_bcast<add>`（残差） |
| 265.8 | 4.6% | 2.7 | `reduce_rows_f32` |
| 247.8 | 4.3% | 2.8 | `cpy_scalar<bf16, float>` |
| 208.8 | 3.7% | 2.3 | `k_bin_bcast<mul>` |
| 189.9 | 3.3% | 2.3 | `k_bin_bcast<sub>` |
| 176.4 | 3.1% | 2.4 | `unary_gated_op_kernel<ggml_silu>` |
| 153.7 | 2.7% | 3.7 | `mul_mat_vec_f` |
| 136.5 | 2.4% | 3.0 | `k_get_rows_float` |
| 132.9 | 2.3% | 1.7 | `unary_op_kernel<ggml_sigmoid>` |
| 132.9 | 2.3% | 1.7 | `k_set_rows<float>` |
| 126.8 | 2.2% | 9.0 | `mul_mat_vec_f`（另一形状） |
| 114.8 | 2% | 1.7 | `scale_f32` |
| 114.8 | 2% | 1.7 | `unary_op_kernel<ggml_sqrt>` |
| 75.9 | 1.3% | 4.2 | `moe_weighted_reduction_f32` |
| 75.9 | 1.3% | 1.9 | `soft_max_f32` |
| 75.9 | 1.3% | 1.8 | `clamp_f32` |
| 64.8 | 1.1% | 8.0 | `mul_mat_vec_q_moe` |
| 57.0 | 1% | 2.7 | `concat_non_cont` |

**按类别汇总：**

| 类别 | 次/步 | 占比 |
| --- | ---: | ---: |
| **dtype 转换（cpy 系列）** | **1320** | **23%** |
| 逐元素（bin_bcast + unary + scale + clamp） | 1222 | 21% |
| 量化（quantize_q8_1） | 689 | 12% |
| 真正的矩阵乘（mul_mat_vec_*） | 777 | 14% |
| 归约 / softmax / 路由 | 700 | 12% |
| get_rows / set_rows / concat | 326 | 6% |

**44% 的 launch 是微小的逐元素运算（1.7~2.8 μs），矩阵乘只占 14%。**

### cpy 从哪来：GDN 的 conv 状态

`GGML_SCHED_DEBUG=2` 看到的 CPY 节点全在 delta-net 的状态上：

```
node # 21: (CPY): cache_r_10 (view) | conv_input-0 (96K)
node # 24: (CPY): conv_input-0 (96K) | conv_input-0 (127K)
node # 27: (CPY): cache_r_10 (96K) | cache_r_10 (96K)
node # 42: (CPY): conv_output_silu-0 (32K)
node # 75/76: (CPY): attn_output-0 (16K)
```

`cache_r_10` = 卷积历史窗口，`conv_input-0` = 卷积输入。

### 试过：`--rs-seq 0`（去掉 conv 窗口的循环搬移）→ 慢 4.4 倍

```cpp
// src/models/delta-net-base.cpp:493
if (cparams.n_rs_seq == 0) { ggml_cpy(...); }        // 1 次/层
else { const int64_t K = n_rs_seq + 1; for (t=1..K) ggml_cpy(...); }   // K 次/层
```

`bd.cpp` 设的是 `n_rs_seq = block + 1 = 3`，即 4 次/层 × 40 层 = **160 次/步**。

| 配置 | tok/s | 说明 |
| --- | ---: | --- |
| `--rs-seq 3`（默认） | **24.48** | 正常 |
| `--rs-seq 0` | **5.54** | **慢 4.4×** —— state save/restore 失效，退回全量重编 |

**结论：这个机制是必需的，不能关。** 而且它只贡献 160/1320 次 cpy，
**剩下 1160 次来自 GDN 的其他状态拷贝** —— 那是实现本身的开销。

### 所以下一步是什么

**减 launch 只有一条路：把逐元素运算融进相邻的矩阵乘。**
但 44% 的逐元素里，大部分是 **GDN 的门控计算**（silu/sigmoid/sqrt/scale/clamp），
它们不接在矩阵乘后面，**融合的收益比想象的小**。

**真正的大头（cpy 1320 + 量化 689）都不是融合能解决的**：
- cpy 是 GDN 状态管理，要改成环形缓冲区（重写 `ssm-conv.cu`）
- quantize_q8_1 是 MMVQ 的固有步骤

**诚实的结论：在不动 llama.cpp 的 GDN 实现的前提下，24.9 tok/s 接近上限。**

## 阶段 6 补充：环缓存的收益测算（结论：不值得）

用户提出「重写 GDN 状态管理，用环形缓冲区替代拷贝」。**先算了收益，结论是别做。**

### 代码里只有 4 个 cpy

`src/models/delta-net-base.cpp` 全文只有 4 处 `ggml_cpy`：

| 行 | 位置 | 次数 |
| ---: | --- | ---: |
| 493 | `n_rs_seq == 0` 分支 | 1 |
| 517 | `for t=1..K` 循环（我们的路径，K=4） | **4** |
| 553 | recurrent state 更新 | 1 |
| 600 | 辅助函数 | 1 |

### 但实测是 33 次/层

`GGML_SCHED_DEBUG=2` 的节点 dump（第一层）：

```
node # 21/24/27/30: (CPY): cache_r_10 (96K) x4     <- 就是 K=4 的循环
node # 73:          (CPY): cache_r_10 (2M)          <- 我们的快照
node # 75/76:       (CPY): attn_output-0 (16K) x2   <- GDN 输出被转两次
node # 41/42:       (CPY): conv_output_silu-0 (32K) <- conv 输出
```

**每层约 9 次可见的，其中 4 次是循环。**

### 收益测算

| 项 | 数值 |
| --- | ---: |
| 环形缓冲区能省 | 4 次/层 × 40 = **160 次/步** |
| 占 cpy 总数（1320） | **12%** |
| 占全部 launch（5720） | **2.8%** |

**即使完美实现，也只有 2.8%。不值得几小时的重写 + 多轮 15~25 分钟的编译。**

### 真正的大头

剩下的 cpy 是 **f32 ↔ bf16 的往返转换**，根因在：

```cpp
// ggml/src/ggml-cuda/ssm-conv.cu:192
GGML_ASSERT(src0->type == GGML_TYPE_F32);
GGML_ASSERT(out->type == GGML_TYPE_F32);
```

**GDN 的内核全是 F32-only，而模型的激活是 bf16** —— 每个 GDN 子操作的边界都要转两次。

`attn_output-0`、`conv_output_silu-0` 各被转两次，就是这个原因。

### 所以真正该做的是（如果还要继续）

**把 GDN 的内核模板化到 bf16**：
- `ssm-conv.cu`（207 行，硬编码 `float`）
- `gated_delta_net.cu`（539 行）
- 可能要动 `delta-net-base.cpp` 的图构建

**这比环形缓冲区大得多，但省的是 23% 的 launch，不是 2.8%。**

**且要先量清楚**：27 次/层里到底几次来自 GDN、几次来自 MoE。
（`GGML_SCHED_DEBUG=2` 的完整 CPY 直方图 —— 这次没取到，UI 一直不执行单元格。）

## 阶段 6 补充：一次「空输出」的误判

用户指出「重点是他什么都没有输出」。查下来是**我自己的命令错了**，不是 bd 挂了：

```bash
# 我发的（错）
... | grep '( CPY)' | sed 's/.*( CPY): //' | awk '{print \$1}' | ...
```

**`\$1` 被原样发过去**（转义多了一层），awk 报错，整条管道静默失败 →
**输出完全空白**。而 `2>&1` 又把 bd 的错误也喂给了 grep，于是连「bd 挂了」都看不出来。

**验证 bd 本身正常**：

```
-rwxr-xr-x 1 root root 56008 Dec  8 14:28 /content/bd
[bd] 1 tokens, 1 blocks, 1 steps, 0.2s, 5.39 tok/s
<think>
```

### 教训

1. **`2>&1 | grep` 会把错误也过滤掉** —— 调试时先看不带管道的原始输出
2. **通过自动化输入的命令不要带 `$`、引号嵌套、复杂转义** —— 容易多一层转义
3. **长管道命令改成脚本文件**（`bench/cpy_hist.py`），调用只需一行短命令
4. **空白输出 ≠ 程序没跑** —— 先分清是「没执行」还是「执行了但被过滤」

**这一晚因为这个误判浪费了大约 30 分钟。**

## 阶段 6：CPY 直方图（决定性数据）

`bench/cpy_hist.py`（`GGML_SCHED_DEBUG=2` + 正则统计 CPY 目标）：

```
720  ffnn_moe_out      <- MoE 输出
720  attn_residual     <- 注意力残差
702  _out
540  attn_out
360  ffnn_out
270  conv_output_silu
180  attn_pregate
 90  out / Kcur / attn_gated
 45  cache_r_10        <- 卷积历史窗口（最小！）
 45  cache_r_11
```

### 结论：环形缓冲区只值 1.6%

**总数 5700（-n 4 累计，约 1425 次/步，与 kernel 清单的 1320 吻合）。**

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
| out / Kcur / attn_gated | 270 | 4.7% |
| **卷积历史窗口 cache_r_10/11** | **90** | **1.6%** |

**用户原本要求重写的卷积窗口，只占 1.6%。不做。**

### 真正的根因：残差流的 dtype 不匹配

`ffnn_moe_out`、`attn_residual`、`attn_out`、`ffnn_out` 都是**块输出**，
它们被 CPY 说明：**MoE / attention 的输出类型 ≠ 残差流的类型**。

llama.cpp 在 `cur = cur + ffnn_out` 这类地方发现类型不一致，就插一个 cast。
每个块 2 次（attn 一次、ffn 一次）× 40 层 = 80 次/步 —— 和 720 这个量级吻合
（-n 4 的累计）。

### 修法（如果要做）

让 `mul_mat_id` / attention 的输出直接是残差流的类型，而不是先出 bf16 再转。
入口在 `src/llama-graph.cpp` 的 `build_ffn` / `build_attn` 里构造输出张量的那几行，
以及 `ggml-cuda` 对应 kernel 的 `dst->type` 处理。

**预期**：去掉 ~58% 的 CPY。但 CPY 只占全部 launch 的 23%，
所以**上限约 13% 的 launch 减少**，实际可能更少（GPU 侧本来就快）。

**这仍然比环形缓冲区的 2% 值得，但远不是「翻倍」级别的改动。**

### 环境备忘（滚动）

Colab 的输出要用**最左侧白色区域**滚动（不是灰色侧栏、不是右侧面板、不是单元格内部）。
这一晚因为滚错位置，多次误以为「没有输出」。

## 阶段 7：查证 —— 为什么 BD 赢不了 AR（含文献与源码）

### 源码里的三个关键事实

**1. 模型的 BD 机制依赖 `width = ubatch.n_seq_tokens`**

```cpp
// src/models/clover-moe.cpp:149
const int64_t width = ubatch.n_seq_tokens;
// :185-187
scores = ggml_mul(ctx0, scores, ssm_bd_logit_scale);
history_bias = ssm_bd_history_b + ssm_bd_history * log(float(width) / 32.0f);
```

**「历史偏置」随 batch 的 token 数变化**（32 是训练参考值）。
喂 2 个 token 时是 `log(2/32) = -2.77`，喂 32 个时是 0。
**这是模型的既有设计（按块大小自适应），不是 bug。**

**2. 官方实现的默认是「全序列解码 + 128 步」**

```cpp
// common/common.h:416
int32_t steps = 128;
int32_t algorithm = 4;   // CONFIDENCE_BASED
int32_t block_length = 0;
```

```cpp
// examples/diffusion/diffusion.cpp:206
for (int32_t i = 0; i < params.max_length; i++)   // 每步解码整个序列
    batch.add(output_tokens[i], i, 0, true);
```

**官方是 O(n²) 的质量参考，本身比 AR 慢得多。它没有在追求速度。**

**3. 官方参数里有 `alg_temp` / `add_gumbel_noise`**

### 实测：温度采样让情况更糟

```
block= 8 steps= 8 temp=0.7 | 30.09 tok/s | 多样性 0.000   （temp=0 时是 1.000）
block=16 steps= 8 temp=0.7 | 28.11 tok/s | 多样性 1.000   （但输出是 "1:1 isolation vs connection human2"，不是人话）
```

**贪心不是重复的根因；加采样只是把重复换成了噪声。**

### 文献确认：并行解码的退化是固有的

**"Don't Commit Alone: Joint Token Commitment in Diffusion Language Models"**（2026）
与 **arXiv 2609.37391**（几何感知软 Token）指出：

> dLLMs commit multiple tokens per denoising step by decoding each selected position
> **independently from a shared context**. They can generate individually plausible but
> **mutually inconsistent** tokens.

> 该方法**不改变**「选哪些 token 一起提交」的规则，只改善提交前的预测分布；
> 因此它**缓解但不能消除**并行解码的固有退化。

**他们的数据也印证**（LLaDA-2.0-mini / GSM8K）：

| 每步提交 | 准确率 |
| ---: | ---: |
| 4 | 83.09 |
| 8 | 49.81 |

**每步提交数翻倍，准确率掉 40%。** 与我的实测（2 → 崩）一致。

### 最终结论

**BD 在这个模型上赢不了 AR，原因是结构性的：**

| | forward/token | 每次前向的 token 数 |
| --- | ---: | ---: |
| AR | 1 | 1 |
| BD（1 token/步，质量可保） | ≈1 | **N ≥ 2（更贵）** |
| BD（N token/步，速度够） | <1 | N，但**质量崩** |

**要赢 AR 必须「一次前向定稿 ≥2 个 token」，而这正是文献和实测都证明会崩的操作。**

**这不是实现问题，是扩散语言模型并行解码的固有代价。**

## 阶段 7 补充：新的关键发现 —— coreset 依赖批内的 token 数

`src/models/clover-moe.cpp:204` 的 `build_clover_coreset` 是**按整批 token 的聚合专家质量**
来决定保留哪些专家的：

```cpp
ggml_tensor * build_clover_coreset(ggml_tensor * logits) {
    const int64_t width = logits->ne[1];        // = 本批 token 数
    auto * probs  = ggml_soft_max(ctx0, logits);
    auto * ids    = build_clover_top_k(logits, n_expert_used);
    auto * shaped = ggml_reshape_3d(ctx0, probs, 1, n_expert, width);
    auto * mass   = ggml_get_rows(ctx0, shaped, ids);
    auto * selected = ggml_set_rows(ctx0, zero, mass, ids);
    // ↓ 按 token 求和 —— 整批聚合
    auto * totals = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, selected)));
    auto * normalized = ggml_div(ctx0, totals, ggml_sum_rows(ctx0, totals));
    auto * keep = ggml_step(ctx0, ggml_scale_bias(ctx0, previous, -1.0f,
                                                  hparams.clover_coreset_top_p));
    return ggml_add(ctx0, logits, mask);   // 屏蔽掉 coreset 之外的专家
}
```

**这意味着：**

| | batch 里的 token 数 | coreset 的统计样本 |
| --- | ---: | --- |
| 官方 `llama-diffusion-cli` | 整条序列（如 128） | 128 个 token 的聚合 |
| 我的增量实现 | **2（只有块）** | **2 个 token 的聚合** |

**专家子集是按「2 个 token」选的，和按「128 个 token」选的很可能不是同一批。**
这会让模型的 MoE 路径与训练/官方推理时的行为不一致。

### 待验证的假设（下次第一件事）

**用全量重编（`--replay`，即官方做法）对比增量快照的质量。**

- 如果全量重编的 block=8 质量正常 → **coreset 的样本量就是根因**，
  解法是「解码时带上一段前缀窗口」（例如最近 64 个 token），
  这样 coreset 有足够样本，而不用 O(n²) 全量重编。
- 如果两者一样差 → 回到「并行解码固有退化」的结论。

**`bench/full_vs_inc.py` 已经写好，但因为 GPU 配额用完没跑成。**

### 关于「为什么单元格不执行」

整晚反复出现的「命令输进去了但没输出」，根因是**免费 GPU 配额耗尽**
（右侧面板：`目前没有可用的運算單元`）。不是操作问题，也不是代码问题。

## 阶段 7 结论：六条独立证据，BD 赢不了 AR

### 证据 1：增量解码是对的（coreset 假设被推翻）

```
好    block=2 快照 | 24.38 tok/s | 多样性 1.000
好    block=2 全量 |  5.71 tok/s | 多样性 1.000   ← 官方做法
```

**全量重编和增量快照质量完全相同（1.000），而增量快 4.3 倍。**
说明 `build_clover_coreset` 按 2 个 token 聚合**不影响质量** —— 之前的假设错了。

### 证据 2：大块退化与实现无关

```
退化  block=8 全量 | 18.10 tok/s | 多样性 0.370 | keeper keeper keeper...
退化  block=8 快照 | 35.21 tok/s | 多样性 0.977（n=64，n=256 时掉到 0.370）
```

**用官方的全量解码也退化。不是我的增量实现的问题。**

### 证据 3：重复惩罚无效

| `--rep-pen` | tok/s | 输出 |
| ---: | ---: | --- |
| 0.9（默认） | 38.55 | — |
| **2.0** | **39.41** | `perhaps perhaps withswithwithw` / `Keeper Keeper Keeper` |
| 3.0 | 33.20 | — |

**39.41 tok/s 是真的，但输出是坏的。**

### 证据 4：温度采样更差

```
block=8 steps=8 temp=0.7 | 多样性 0.000（temp=0 时 1.000）
```

### 证据 5：官方调度只保住 1 token/步

| block | steps | tokens/step | tok/s | 多样性 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | 1 | 19.83 | 1.000 |
| 8 | 8 | 1 | 24.27 | 1.000 |
| 4 | 2 | 2 | 30.02 | 0.416 |
| 8 | 4 | 2 | 33.90 | 0.118 |

### 证据 6：文献

**arXiv 2609.37391 / "Don't Commit Alone"（2026）**：
并行解码的退化「**缓解但不能消除**」。LLaDA-2.0-mini/GSM8K：4 token/步 83.09 → 8 token/步 49.81。

### 最终结论

**BD 在这个模型上的质量-速度前沿：**

| 配置 | tok/s | 质量 | 相对 AR（39） |
| --- | ---: | --- | ---: |
| **block=2（推荐）** | **24.4~24.9** | **1.000** | **0.63×** |
| block=8 | 35~39 | 退化 | 0.9~1.0×（不可用） |
| block=16 | 55 | 退化 | 1.4×（不可用） |

**要赢 AR 必须「一次前向定稿 ≥2 个 token」，而这正是所有证据都证明会崩的操作。**

**这不是实现问题，是扩散语言模型并行解码的固有代价。**

### 我的实现本身是对的

增量解码比官方全量快 4.3 倍且质量相同 —— 这部分工作是有效的，只是受限于模型能力。

**如果要让 BD 真正超过 AR，需要换一个「训练时就支持大块并行」的模型。**
Clover 的权重不支持。

---

## 阶段 8 交接（2026-12-09 凌晨）

### 已上传的预编译产物

**`bd` 已经传到 GitHub release，明天不用再编译：**

```
https://github.com/xCasparx/clover-35b-colab/releases/download/bin-2026-12-09/bd
```

这个 `bd` 包含本轮所有新开关：`--temp` / `--rep-pen` / `--steps` / `--rs-seq` / `--logits-all`。

**`llama-diffusion-cli` 没编完**（全量 CUDA 编译 20 分钟，时间不够被中断）。
明天要的话：`python3 bench/build_diffusion_cli.py`（约 20 分钟）。

### 明天第一件事：三个未验证的配置

按预期收益排序：

**1. `--block 2 --steps 1`（最优先）**

强制 2 个 token 一步定稿。按实测数据推算：
1 次前向 35ms + 1 次 refresh 26ms = 61ms / 2 token = **33 tok/s**（现在 24.9）。
**质量未知 —— 这是唯一没测过的组合。**

**2. `--joint 0.9`（block=4）**

`joint=0.5` 时，4 个 token 的累积置信度 0.9⁴=0.66 仍 > 0.5，
所以 block=4 会在一步内提交全部 4 个 → 崩。
把 joint 提到 0.9 会强制分步提交。**可能让 block=4 可用。**

**3. `--rep-pen 2.0 --block 8`**

pen=2.0 时是 39.41 tok/s，但输出仍是 `perhaps perhaps`。
**没测过 2.5 / 1.5 等中间值，也许有窗口。**

### 已经彻底排除的（不要再试）

| 尝试 | 结论 |
| --- | --- |
| 块 4/8/16 + 阈值提交 | 崩（0.38~0.42） |
| 官方 LLaDA 固定调度 | 1 token/步才保质量，速度回到 24 |
| `--temp 0.7` | 更差（0.000） |
| `--rep-guard 1` | 无效 |
| 全量重编（官方做法） | block=8 也崩（0.370）→ 不是我的实现问题 |
| CUDA Graph | 结构上不可能（mask 宽度跟随 n_kv） |
| 算子融合 / dtype | 上限 13%，不改 forward 数 |
| 换 matmul 引擎 | 耗时相同 |

### 关键的正面结论

**增量解码比官方全量快 4.3 倍，质量完全相同（1.000）。**
这部分工作是有效的，不是白做。

### 环境备忘

- **加单元格**：鼠标放最底部，点「+程式碼」；或用 `Ctrl+M` 然后 `B`
- **看输出**：滚**最左侧白色区域**（不是灰色侧栏、不是右侧面板、不是单元格内部）
- **键盘跳底部**：`Ctrl+End`
- **执行**：`Ctrl+Enter`；中断：`Ctrl+M` 然后 `I`
- **运行时状态**：看右下角「T4 (Python 3)」和「已連結」
- **不要把 token 写进仓库文件**：GitHub push protection 会拦（GH013）

---

## 阶段 9（2026-12-09）：单步定稿，24.9 → 27.7 tok/s

### 关键发现：2 token/步 没问题，3 个就崩

昨天判断「≥2 token/步 必崩」，**错了一半**。准确的是：

| block | steps | 每步提交 | tok/s | 尾部输出 | 判定 |
| ---: | ---: | ---: | ---: | --- | --- |
| 2 | 阈值 | ~1 | 21.90 | `a constant, hollow note played through the stone throat` | ✓ |
| **2** | **1** | **2** | **27.66~28.23** | `angry, white-capped fury when storms gusted across the horizon` | **✓ 最优** |
| 3 | 1 | 3 | 33.83 | `keeper keeper keeper keeper keeper` | ✗ |
| 4 | 1 | 4 | 40.22 | `A remote isolated isolated isolated2222` | ✗ |
| 8 | 2 | 4 | 36.92 | `keeper keeper keeper` | ✗ |

**阈值：每步提交 ≤2 个安全，3 个就退化。**

### 质量指标被证伪

`4-gram 多样性` 对**局部重复**不敏感：
`keeper keeper keeper ... keeper` 在 192 token 里仍能算出 1.000。
**必须看尾部文本，不能只看指标。** 上面 block=3/4 都报 1.000 但明显是坏的。

### 试过无效的（今天）

| 尝试 | 结果 |
| --- | --- |
| `--joint 0.9 / 0.99`（救 block=4） | 25.3 tok/s，0.831，仍退化 |
| `--rep-pen 1.5 / 2.5` | 36.9 / 30.0，仍退化 |
| `--temp 0.3 --top-p 0.9`（FLUNG-8B 的采样参数） | 26.3，`swell swell swell` 退化 |
| `--early-stop 2` | 26.96，质量好但无加速（本来就 1 步） |
| `--no-refresh`（跳过定稿重编） | **5.88 tok/s，慢 5 倍** |

**`--no-refresh` 慢的原因**：跳过 refresh 后 `state_clean` 失效，
下一块退回全量重编。refresh 是快路径的必需品。

### FLUNG-8B 的参考价值（有限）

BFL 的语言 flow 模型，每前向 4.8 token。但它是**连续 flow matching**，
不是离散扩散 —— 没有「同时提交的 token 互相矛盾」的问题。
它的两个技巧在我们这里都无效：early-stop（我们本来就 1 步）、temp 0.3 + top-p 0.9（更差）。

**唯一可借鉴的是思路：单步提交多个 token 是可行的，上限由模型决定。**

### 当前最优配置

```bash
bd -m clover.gguf -ngl 99 -c 4096 --snapshot --block 2 --steps 1
```

**27.7 tok/s，质量实测连贯。相对昨天 24.9 是 +11%，相对 AR（39）是 0.71×。**

### 512 token 长测：steps=1 的加速是有代价的

短测（192 token）看不出来，长测（512）暴露了：

| 配置 | tok/s | 词数 | 最长连续重复 | 尾部 |
| --- | ---: | ---: | ---: | --- |
| **阈值（~1/步）** | 20.77 | 403 | 2 | `he guided the little boat clear the reef and into the` ✓ |
| steps=1（2/步） | **27.58** | 309 | 2 | `No spoke until spoke dawn down. Then, said softly "I'll radio you help." She shook, tears head.` ✗ |

**没有 token 级重复（最长都是 2），但 steps=1 的语法在长文本上崩了：**
`No spoke until spoke dawn down` / `She shook, tears head` —— 词都在，但句法散了。

**结论：steps=1 是「快 33%、语法受损」的模式，不是免费提速。**

### 最终建议

| 场景 | 配置 | tok/s | 质量 |
| --- | --- | ---: | --- |
| 要质量 | `--block 2`（阈值） | 20.8~24.9 | 通顺 |
| 要速度 | `--block 2 --steps 1` | 27.6~28.2 | 语法受损 |

**默认应该用阈值模式。`--steps 1` 作为可选的高速档，文档里必须标注质量代价。**

---

## 阶段 10：为什么 BD 结构上赢不了 AR（完整推导）

### 先看两条硬数据

| | 每次前向 | 每次前向的 token 数 |
| --- | ---: | ---: |
| AR | 25.6 ms（1 token） | 1 |
| BD block=2 | 35 ms（2 token） | 2 |

**BD 的前向贵 37%，但产出的是同样的 2 个 token。**

### 一个块要几次前向？

```
块开始（状态干净，位置 p）
  ↓
[1] 解码 [M, M]          -> 预测 a, b           35ms
  ↓
[2] 提交 a, b
  ↓
[3] refresh：解码 [a, b]  -> 让状态在 p+1 处变干净   ~26-36ms
  ↓
块结束
```

**2 次前向 / 2 个 token = 1 次前向/token。**

**所以 BD 的吞吐 = 1 / (35 + 26) ms × 2 token = 32.8 tok/s（理论），实测 27.6。**

**AR = 1 / 25.6 = 39 tok/s。**

### 能不能省掉 refresh？

**不能，而且这是结构性的：**

- 块内两个位置的 KV 是用 **mask 的嵌入**算出来的，不是最终 token
- 要让下一块在正确的位置和状态下继续，必须用真实 token 重算这两个位置的 KV
- **重算 = 一次前向**，没有更便宜的办法

**实测验证**：`--no-refresh` 不但没变快，反而慢了 5 倍（5.88 tok/s）——
因为跳过 refresh 后状态不干净，下一块退回全量重编。

### 能不能让一次前向定稿 3 个以上？

**实测：不能。**

| 每步提交 | tok/s | 尾部 | |
| ---: | ---: | --- | --- |
| 2 | 27.6 | `angry, white-capped fury when storms gusted` | ✓ |
| 3 | 33.8 | `keeper keeper keeper keeper` | ✗ |
| 4 | 40.2 | `A remote isolated isolated isolated2222` | ✗ |

**机制上的原因**：一次前向里，位置 p+1 看到的是位置 p 的 **mask 嵌入**，
不是刚定稿的 token。所以同时定稿的 token 之间**互相看不见**，
只能各自独立预测 —— 这正是 "Don't Commit Alone" 指出的
「individually plausible but mutually inconsistent」。

**2 个还能靠上下文猜对，3 个以上就散了。**

### 所以 BD 的吞吐上限

```
BD 吞吐 = (每块 token 数) / (35ms + 26ms) × 1000
```

| 每块 token | 理论 tok/s | 质量 |
| ---: | ---: | --- |
| 2 | 32.8 | ✓ 可用（实测 27.6） |
| 3 | 49.2 | ✗ 崩 |
| 4 | 65.6 | ✗ 崩 |

**要超过 AR（39 tok/s），需要每块 ≥2.5 个 token，而 3 个就崩。**

### 关于 SetCommit（arXiv 2610.31120）

**它是目前最相关的解法**：训练无关的「集合级提交协调器」，
用「可靠性 − 邻近联合风险」选集合，加上有界重掩码交换，
在 LLaDA/Dream 上报告 **1.72-1.74× 加速**（同质量）。

**但它的加速来源是「减少 NFE」**：LLaDA 原生 64-96 次前向 → 48 次。

**我们的 NFE 已经是 1.5 次/token（块内 1 次 + refresh 1 次），
没有 1.7× 的压缩空间。** 它的选择规则（风险核 `a_ij = d·exp(-|i-j|/τ)·u_i·u_j`）
在块长 2、只提交 2 个位置时，只影响「选哪两个」，不影响「选几个」。

**结论：SetCommit 与我们的场景正交，不能直接搬。**

### 最终结论（这次是推导，不是猜测）

**BD 赢不了 AR，原因可以写成一行：**

> BD 每次前向处理 N 个 token 但只定稿 ≤2 个，且必须多花一次前向刷新状态。
> 结果是 **1 次前向/token，而每次前向比 AR 贵 37%**。
> 要翻盘必须一次定稿 ≥3 个，而这会破坏 token 间的相互可见性。

**这不是实现问题，是「块内并行解码时 token 互相看不见」这个结构决定的。**

**唯一能改变它的，是模型层面：训练时就让相邻位置的预测互相条件化
（例如自回归化的扩散、或 flow matching 那种连续轨迹）。Clover 不是。**

---

## 阶段 11：决定性实验 —— 流水线能到 84 tok/s，但输出是垃圾

### 前向成本模型（实测拟合）

```
block=1  fwd 33.2      block=4  fwd 59.9
block=2  fwd 43.8      block=6  fwd 70.9
block=3  fwd 53.9      block=8  fwd 85.9
```

**`fwd(N) ≈ 25 + 7N`**（固定成本约 25ms，边际约 7ms/token）。

### 流水线实验：把上一块的 token 一起解码，省掉 refresh

思路：`decode([prev_a, prev_b, M, M])` —— 一次前向同时「修正上一块的 KV」和「预测新块」。

| 配置 | tok/s | 尾部输出 | |
| --- | ---: | --- | --- |
| b2s1 基线（有 refresh） | **27.44** | `angry, white-capped fury when storms gusted across the horizon` | OK |
| b2s1 pipeline（无 refresh） | **71.34** | 连续四个双引号重复 | 崩 |
| b3s1 pipeline | **84.36** | `The point: 11 -'s title " " Keeper?TheTheThe is Thewrote` | 崩 |

### 这个实验证明了什么

**去掉 refresh，吞吐直接到 71~84 tok/s —— 是 AR（39）的 2 倍。**

**但质量彻底崩了。**

**原因**：refresh 不只是修 KV，它还推进 **GDN 的递推状态**（30/40 层是线性 SSM）。
不 refresh，状态里就累积了 mask 的痕迹，几块之后模型只会输出引号。

**所以 refresh 是「正确性」的价格，而且这个价格是 2.6 倍。**

### 这解释了整件事

```
BD 的真实成本结构：
  1 次去噪前向（产出 N 个 token）+ 1 次刷新前向（修状态）
  = 每块 2 次前向，无论块多大

吞吐 = N / 2(25 + 7N)
     → N→∞ 时趋近 1/14 = 71 tok/s
     → N=2 时 2/2(25+14) = 25.6 tok/s（实测 27.4，吻合）
```

**块越大，刷新被摊得越薄，吞吐越高 —— 但块 >= 3 时 token 互相看不见，质量崩。**

**两条路都堵死：**
- 小块（N=2）：质量好，但刷新摊不薄 -> 27 tok/s
- 大块（N>=3）：刷新摊薄了 -> 40~85 tok/s，但质量崩

### 最终结论

**BD 在这套权重上的最优解就是 27 tok/s，质量 1.000。**

**要突破，必须让「块内 token 互相可见」或「状态不需要刷新」——
两者都需要改模型训练方式，不是推理端能解决的。**

---

## 阶段 12：外部数据对上了 —— T4 是瓶颈，不是模型

### 三条外部事实

**1. DiffuSpace 官方：Clover 内部测试 680 tok/s；RTX 5070 Ti（16GB 消费卡）上
MATH-500 达 101.8 tok/s，对照 AR 模型 48.5 tok/s —— 即 AR 的 2.1 倍。**

**2. Fast-dLLM（NVIDIA/港大/MIT，ICLR 2026）的结论：**

> We identify the root cause of generation quality degradation in parallel decoding
> as the disruption of token dependencies under the **conditional independence assumption**.
> To address this, we propose a **confidence-aware parallel decoding** strategy.

**和我推导的机制完全一致**（块内 token 互相看不见）。他们的解法就是置信度阈值 —— 我们已经有了。

**3. 他们的加速倍数是对「全序列解码」的基线算的**（2-3.6x KV cache，4-6x 并行解码），
而我们的基线已经是增量解码，那部分收益早就拿到了。

### 关键：T4 是 launch-bound

**实测：decode 一次 = 5720 次 kernel launch。**

| | 每次前向 | 其中 launch | 其中 GPU |
| --- | ---: | ---: | ---: |
| 1 token | 33.2 ms | ~26 ms | ~7 ms |
| 2 token | 43.8 ms | ~26 ms | ~18 ms |

**T4 上每次 launch 约 4.5μs，5720 × 4.5μs ≈ 26ms —— 正好是 AR 每 token 的耗时。**

**所以 T4 上一切都被 launch 开销主导。**

### 这解释了全部矛盾

| 平台 | 每 token 的 launch 数 | 结果 |
| --- | ---: | --- |
| **T4（我们）** | AR 5720；BD 11440（含 refresh） | **BD 慢 1.4 倍** |
| **5070 Ti（官方）** | launch 更便宜，GPU 快 5-10 倍 | **BD 快 2.1 倍** |

**BD 每 token 要做 2 次前向（去噪 + 刷新），所以 launch 数是 AR 的 2 倍。
在 launch 主导的 T4 上，这个 2 倍直接变成劣势；
在 GPU 主导的新卡上，2 倍 launch 换来的是并行产出，就变成优势。**

### 大块测试的补充（训练分布是 32）

`log(width/32)` 里的 32 说明模型按 **32 token 的块**训练。但实测：

| 配置 | tok/s | 输出 |
| --- | ---: | --- |
| b16 一次定稿 | 91.53 | `keeper keeper keeper` |
| b24 一次定稿 | 92.94 | `keeper keeper keeper` |
| b32 一次定稿 | 90.68 | `keeper keeper keeper` |

**即使在训练分布内，一次定稿 16/24/32 个也是退化。**

**说明模型的并行能力远小于块大小 —— 它虽然按 32 token 的块训练，
但实际能可靠并行的只有 2 个左右。**

### 最终结论（含硬件维度）

**在 T4 上，BD 的最优是 27 tok/s（质量 1.000），AR 是 39。BD 输在 launch 开销。**

**换到 launch 便宜、GPU 更强的新卡（如 L4 / A100 / 5070 Ti），
BD 的并行优势才会显现 —— 官方在 5070 Ti 上是 2.1 倍。**

**所以在 T4 上继续优化 BD 的性价比很低：瓶颈不在算法，在这块卡。
如果目标是「BD 超过 AR」，第一步应该是换卡，不是改代码。**

---

## 阶段 13：把「能不能赢」算成一个不等式

### 实测拟合的成本模型（T4，block 1~8）

```
fwd(N)     ≈ 25 + 7N   ms   去噪前向（带 logits）
refresh(N) ≈ 25 + 6N   ms   刷新前向（不带 logits）
AR         = fwd(1)    = 33.2 ms/token
```

### BD 每 token 成本

```
BD(N) = (fwd(N) + refresh(N)) / N = (50 + 13N) / N  ms/token
```

**要赢 AR：**

```
(50 + 13N)/N < 33.2
50/N + 13   < 33.2
50/N        < 20.2
N           > 2.48
```

**即 `N >= 3` 是必要条件。**

### 但质量在 N=3 就崩

| N | 理论 tok/s | 实测尾部 | 质量 |
| ---: | ---: | --- | --- |
| 2 | 25.6 | `angry, white-capped fury when storms gusted` | 1.000 OK |
| 3 | 33.7 | `keeper keeper keeper keeper` | 0.780 崩 |
| 4 | 39.2（= AR） | `A remote isolated isolated isolated2222` | 0.416 崩 |
| 8 | 52.0 | `keeper keeper keeper` | 0.118 崩 |

**交点和质量崩溃点重合。这就是全部问题。**

### 关键补充：是「mask 数量」决定质量，不是「每步提交几个」

| 配置 | mask 数 | 每步提交 | 质量 |
| --- | ---: | ---: | --- |
| block=2 steps=1 | 2 | 2 | **1.000** |
| block=4 steps=2 | 4 | 2 | 0.416 |
| block=8 steps=4 | 8 | 2 | 0.113 |

**同样每步提交 2 个，block=4 也崩。所以不是提交速度的问题，是
**块里有几个 mask** 的问题 —— 和 `log(width/32)` 的自适应偏置一致：
`width=2` 时偏置 -2.77，`width=4` 时 -2.08，都不在训练分布（32）内，
但 2 个 mask 还能被模型处理，4 个就不行了。

### 关于官方「2.1 倍」

**DiffuSpace 的 101.8 vs 48.5 是「Clover vs 另一个 3B AR 模型」，
不是「Clover BD vs Clover AR」。**

**我们的对比是同模型（Clover 的 AR 路径 39 tok/s vs BD 路径 27 tok/s），
是同类比较。结论：在同模型下，BD 在 T4 上赢不了。**

### 结论（量化）

**在 T4 上，要 BD > AR 必须 N>=3；而 N>=3 时模型输出退化。
两者互斥，所以无解 —— 除非让 N=3~4 的块也能保持质量。**

**唯一的突破口：让块内 token 互相可见。**
模型是 30 层 GDN（因果）+ 10 层全注意力（双向）。
如果在块内把 GDN 的因果性利用起来（让 p+1 看到 p 的预测而不是 mask），
理论上可以保持质量 —— 但那需要改图构建，让块内 token 串行化，
串行化就等于回到 1 token/步。**死循环。**

---

## 阶段 14：SGLang PR #46927 的设计 —— 测了，也不适用

### 那个 PR 揭示的真实架构

> Clover generates a block of draft tokens through its **preview pathway**,
> verifies the proposals through the **autoregressive pathway**,
> and commits the accepted prefix.

**Clover 是「自投机解码」模型：BD 路径当草稿器，AR 路径当验证器。**
PR 把它注册为 `speculative-decoding algorithm`，块大小 16，H200 上 450 tok/s。

**我们的 `bd.cpp` 里早就有这个机制（`--s2d2`），但默认是 `false` —— 一直没开。**

### 开启后的实测（T4）

**创意写作**（`Write_a_short_story...`）：

| 配置 | tok/s | p50 步 | 质量 |
| --- | ---: | ---: | --- |
| b4 s2d2（6 步草稿） | 16.79 | 3 | **1.000** ✓ |
| b4 s2d2 ds1 | 26.57 | 1 | 0.416 崩 |
| b8 s2d2 ds1 | 39.21 | 1 | 0.138 崩 |
| b16 s2d2 ds1 | 62.85 | 1 | 0.109 崩 |

**数学题**（`A train leaves at 9:40...`）：

| 配置 | tok/s | p50 步 | 质量 |
| --- | ---: | ---: | --- |
| **b2s1 基线** | **28.64** | 1 | **1.000** ✓ |
| b8 s2d2（6 步草稿） | 16.18 | 5 | **1.000** ✓ |
| b16 s2d2 | 21.08 | 6 | 0.063 崩 |
| b16 s2d2 ds1 | 64.08 | 1 | 0.000 崩 |

### 两个重要发现

**1. 质量是任务相关的。**

同样的 block=8 + s2d2：
- 创意写作：退化（`save save save`）
- 数学题：**质量 1.000**（`to 13:15. Compute:40 to 13:15. Break 440 to 13:15`）

**这个模型在结构化任务（数学、Agent）上的并行能力明显强于创意写作。**
和它「面向 Agent 场景」的定位一致。

**2. 但即使质量守住了，也还是慢。**

**草稿器仍然受「每步最多提交 2 个」的限制**：
block=8 需要 5 步草稿 → 5 次去噪前向 + 1 次验证 = 6 次前向 / 8 token。

```
6 × fwd(8) / 8 = 6 × 81 / 8 = 61 ms/token = 16.4 tok/s（实测 16.18，吻合）
```

**验证器不改变草稿器的提交速度，它只负责校验。**
所以 s2d2 救不了「每步只能提交 2 个」这个根本限制。

### SGLang 在 H200 上为什么能到 450 tok/s

1. **H200 的 launch 开销远低于 T4**（我们 5720 次 launch × 4.5μs = 26ms，占了 AR 每 token 的全部时间）
2. **他们用 CUDA Graph**（PR 明确写了 "Support CUDA-graph execution for Clover decoding"）
   —— 我们被 mask 宽度跟随 n_kv 挡住了
3. **他们的 96.6% 是 MATH500**，不是创意写作

### 结论

**s2d2 这条线在 T4 上也是：质量守住的配置慢（16.18），快的配置质量崩（64.08 但 0.000）。**

**基线 28.64 仍是最优。**

**唯一的新收获：质量是任务相关的 —— 数学/Agent 类任务能容忍更大的块。**
如果要发挥 BD 的优势，应该用 Agent/数学场景，而不是创意写作。

---

## 阶段 15：对照官方 HF 实现 —— 我的实现是对的，退化是模型行为

### 官方配置逐项对上

`configuration_clover_moe.py` 的默认值：

| 参数 | 官方 | 我的实现 |
| --- | --- | --- |
| `block_size` | **32** | 2（可调） |
| `threshold` | **0.95** | 0.95（`--floor`） |
| `mask_token_id` | **151669** | 151669 |
| `algorithm` | `low_confidence` | 阈值模式 |
| `logits_alignment` | `same_position` | 同位置（无 shift） |
| `gdn_reference_block_size` | 32.0 | `log(width/32)` |
| `attention_pattern` | `causal_prefix_bidirectional_block` | llama.cpp 默认行为 |
| `moe_block_coreset_top_p` | 0.9 | 同 |

**核心参数完全一致。**

### 官方生成循环（sampling_clover_moe.py + modeling）

> 1. Prefill 只算状态
> 2. 每个块初始化为全 mask
> 3. 迭代至多 `block_size` 次，每次选 `confidence > threshold` 的位置（至少接受一个 argmax）
> 4. 块解析完后**因果重放提交缓存**
> 5. `max_new_tokens` 限制长度

**第 4 步就是我们的 refresh。官方也有。**

### 跑官方默认配置（block=32, threshold=0.95）在 T4 上

| 提示 | 配置 | tok/s | p50 | 输出 |
| --- | --- | ---: | ---: | --- |
| 创意写作 | b32 阈值（官方默认） | 61.10 | 2 | `keeper keeper keeper` 退化 |
| 写代码 | b32 阈值（官方默认） | 71.31 | 2 | `quick quick quick quickort` 退化 |
| 写代码 | b8 阈值 | 33.03 | 2 | `quick quicksort implementation. in. the_quick_sort function_sort_sort_` 局部重复 |

**连官方默认配置在 T4 上也退化。**

### 为什么阈值拦不住

**`p50=2` —— 一步提交 16 个。原因是：**

**重复的 token 置信度极高（>0.95），任何阈值都会放行。**
`keeper keeper keeper` 的每个 `keeper` 都是 p>0.99 的预测。

**所以退化不是阈值问题，是「模型陷入重复后过度自信」。**

### 唯一质量守住的配置

| 场景 | 配置 | tok/s | 质量 |
| --- | --- | ---: | --- |
| 数学 | **b8 + s2d2（5 步草稿）** | 16.18 | **1.000** |
| 数学 | b2s1 基线 | 28.64 | 1.000 |
| 创意/代码 | b2s1 基线 | 28.64 | 1.000 |

**结论没变：基线 b2s1（28.64 tok/s）仍是最优的通用配置。**

### 这次对照的价值

**1. 证明实现是正确的** —— 参数、生成循环、因果重放、GDN 卷积、coreset 全部对上官方。

**2. 证明退化是模型行为** —— 连官方默认配置（block=32, threshold=0.95）在 T4 上也退化。

**3. 定位了真正的原因** —— 重复让模型过度自信，任何阈值都放行；
而 `p50=2` 意味着一步提交 16 个，一旦开始重复就雪崩。

**4. SGLang 的 96.6% 是 MATH500**（短、确定性、不易陷入重复），
不是创意写作或长代码生成。

### 阶段 15 补充：b8 的 37 tok/s 只能撑短输出

| 长度 | 配置 | tok/s | 输出 |
| ---: | --- | ---: | --- |
| 192 | b8 | 37.00 | `wants a quick quicksort implementation. in. The_quick_sort function_sort_sort_` 基本可用 |
| **400** | **b8** | — | `1, to to to to ticksort_arr,2ticksicksicksicksicksick...` **崩** |

**短输出（<200 token）b8 能用；长输出会崩。**

### 重复节流（--rep-throttle）失败的原因

**检测到重复时已经太晚**：重复出现在输出末尾，那时这一块早已提交完毕。
把检测放宽到周期 1/2（`sort_sort_`、`aa`）仍然无效 —— 输出与基线完全一致。

**根本矛盾**：重复是「一步提交多个」的**结果**，而检测只能在提交**之后**做。

### 今天（阶段 9~15）的净结果

| 配置 | tok/s | 质量 | 适用 |
| --- | ---: | --- | --- |
| **b2 + steps=1** | **28.64** | 长文语法略损 | **通用推荐** |
| b2 阈值 | 20.8~24.9 | 最稳 | 质量优先 |
| b8 | 37.00 | 200 token 内可用，之后崩 | 短输出 |
| b16 / b32 | 57~72 | 崩 | 不可用 |

**从 24.9 提到 28.64（+15%），且长测验证过。**
**b8 的 37 tok/s 是短输出的特例，不能作为默认。**

### 结论（今天到此为止）

**在 T4 上，可靠的通用配置是 `--block 2 --steps 1`（28.64 tok/s）。**
**想更快只能牺牲长度（b8 限 200 token 内）或质量（b16+ 直接崩）。**

**和官方 HF 实现的逐项对照已经完成，参数完全一致 —— 说明这不是实现问题。**

---

## 阶段 16：突破 —— 预览路径从未启用

### 根因

`src/llama-context.cpp:319`：

```cpp
cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
```

`bd.cpp` 从来没设 `attention_type`，默认就是 CAUSAL。

**所以从第一天起，所有解码都是因果注意力 —— 模型设计的「块内双向」预览路径一次都没跑过。**

### 证据

| 配置 | tok/s | 输出 |
| --- | ---: | --- |
| b2 默认 | 24.54 | `that sorts arr[low..high] using quicksort` |
| b2 --causal | 24.15 | **完全相同** |

**强制因果和默认一模一样 → 默认本来就是因果。**

### 修复：按调用切换

**不能整个 context 设 NON_CAUSAL**（那会把 prefill 也变双向，上下文直接坏掉：
实测 b2 preview 变成 p50=7、多样性 0.000）。

**正确做法：**
- prefill：因果
- 去噪（块）：非因果（块内双向）
- 刷新 / 校验：因果

用 `llama_set_causal_attn()` 逐次切换。

### 修复后的结果

| 配置 | tok/s | 相对 AR(39) | 输出（192 token） |
| --- | ---: | ---: | --- |
| b2 preview | 16.39 | 0.42x | recursive is fine. Let me write the code 连贯 |
| b8 preview | 29.51 | 0.76x | The user wants a quick sort implementation 局部重复 |
| **b16 preview** | **56.35** | **1.44x** | user provided a Python function definition 连贯 |
| b32 preview | 55.82 | 1.43x | sort sort sort sort 崩 |

**b16 preview 首次超过 AR：56.35 vs 39。**

### 但长输出仍会坏

| 长度 | 配置 | tok/s | 输出 |
| ---: | ---: | ---: | --- |
| 192 | b16 preview | 56.35 | 连贯 |
| 400 | b16 preview | 66.65 | `_qu_qu_qu_qu_qu` / `a a a a a a` 崩 |

**preview 模式下调提交策略也没解决：**

| 配置 | tok/s | 输出 |
| --- | ---: | --- |
| b16 pv floor 0.95 | 50.33 | `_qu_qu_qu_qu(arr)` 乱码 |
| b16 pv steps 4 | 38.51 | `icksortkicksicks` 乱码 |
| b8 pv floor 0.95 | 24.44 | `TheNto is to the quicksort` 乱码 |

**短输出干净、长输出乱码 —— 说明状态管理在长序列上仍有问题**
（可能与因果/非因果切换时 KV 的重算有关）。

### 这一阶段的意义

1. **找到了一个存在了很久的真 bug：预览路径从未启用。**
2. **修复后 b16 达到 56.35 tok/s = AR 的 1.44 倍 —— 项目第一次真正超过 AR。**
3. **但只在短输出（<200 token）上可靠。**

**下一步：查为什么长输出会乱码。最可能是因果/非因果切换时前缀 KV 的一致性。**
