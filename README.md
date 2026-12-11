# Clover-35B-A3B on Colab T4

在**免费 Colab T4（15 GB）**上跑 [Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)
（MiniPlus **3.41 bit** GGUF，13.74 GB），带一个暗色聊天界面，另附**自己实现的块扩散去噪**。

不是包装脚本，是踩完全部坑之后能复现的最小集合。

---

## 一句话结论

**自回归（AR）在 T4 上是 39 tok/s**（NanoPlus 实测；MiniPlus 的 AR 基线尚未测）。

**块扩散（BD）当前最优：MiniPlus (3.41bpw) + `--block 2`，24 tok/s，4 个提示词全部正常
（最长实测 2048 token / 1206 词仍干净）。**

**`--block 3` 能到 31 tok/s，但只有 2/4 提示词正常** —— 长文散文（技术解释、故事）会退化成
`plain` / `ara` 循环。详见 [SUMMARY.md 第二十一节](docs/SUMMARY.md)。

**关键结论：BD 的质量瓶颈是权重精度。** 2.9bpw 的 NanoPlus 在 block=4 就崩（275 次连续重复）；
3.41bpw 的 MiniPlus 让 block=2/3 变得可用。

> 完整数据、机制分析、外部对照 → **[docs/SUMMARY.md](docs/SUMMARY.md)**

---

## 📚 深入阅读（按你想知道的选）

| 我想知道… | 看这份 | 内容 |
| --- | --- | --- |
| **这个项目的一切** | **[docs/PROJECT.md](docs/PROJECT.md)** | 248 次提交的完整历史、每个文件干什么、6 个真 bug 的代码位置、6 个机制解释、14 条方法论 |
| **现在能跑到多快、为什么** | **[docs/SUMMARY.md](docs/SUMMARY.md)** | 20 节实验记录：结论、三条硬约束、全部数据 |
| **接下来该做什么** | **[docs/TODO.md](docs/TODO.md)** | 已死路清单（22 条）+ 下一步（换卡跑更高精度） |
| **NanoPlus 阶段试过什么** | **[docs/BD-STAGE4.md](docs/BD-STAGE4.md)** | 516 行实验索引：kernel 清单、CPY 直方图、成本模型、13 条教训 |
| **别人怎么实现的** | **[docs/EXTERNAL.md](docs/EXTERNAL.md)** | FastLLM / CMF / PolyStrata / OxBee 四份对照分析 |
| **自回归路径的剖析** | **[docs/PERF.md](docs/PERF.md)** | kernel 分布、融合分析、39 tok/s 是怎么来的 |
| **当时的完整推理过程** | [docs/archive/BD-STAGE4-full.md](docs/archive/BD-STAGE4-full.md) | 3132 行叙述版（含错误与自我更正） |

### 直接上手

| 我想… | 用什么 |
| --- | --- |
| 一键在 Colab 跑起来 | [Clover-T4-一键启动.ipynb](Clover-T4-一键启动.ipynb)（3 个单元：部署 → 启动 → 状态） |
| 换服务器后重新部署 | `python3 bench/redeploy.py` |
| 验证部署是否正常 | `python3 bench/verify_notebook.py`（逐单元跑 notebook） |
| 测三档模式 | `python3 bench/test_modes.py` |
| 测多提示词可靠性 | `python3 bench/reliability.py` |
| 测 b2/b3 长上下文 | `python3 bench/verify_b2b3.py` |

### 直接跳转到具体问题

| 问题 | 位置 |
| --- | --- |
| 为什么每步只能提交 2 个 token？ | [PROJECT.md · 机制解释 §1](docs/PROJECT.md) |
| 为什么刷新前向不可省？ | [PROJECT.md · 机制解释 §2](docs/PROJECT.md) |
| 为什么小块反而更快？ | [PROJECT.md · 机制解释 §3](docs/PROJECT.md) |
| 为什么单次前向 37ms 降不下来？ | [PROJECT.md · 机制解释 §4](docs/PROJECT.md) |
| 为什么 CUDA Graph 用不上？ | [PROJECT.md · 机制解释 §5](docs/PROJECT.md) |
| 为什么 T4 上 BD 赢不了 AR？ | [PROJECT.md · 机制解释 §6](docs/PROJECT.md) |
| 哪些路已经试死了？ | [TODO.md · 已死路清单](docs/TODO.md) |
| block=3 是怎么找到的？ | [SUMMARY.md · 第十八节](docs/SUMMARY.md) |
| 精度假设怎么验证的？ | [SUMMARY.md · 第十六节](docs/SUMMARY.md) |
| 预览路径 bug 是什么？ | [SUMMARY.md · 第十六节](docs/SUMMARY.md) |

### 外部链接

| 资源 | 说明 |
| --- | --- |
| [HF: Diffuspace/Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) | 官方权重 + `modeling_clover_moe.py` |
| [HF: IsValorum/MiniPlus-GGUF](https://huggingface.co/IsValorum/Clover-35B-A3B-Preview-APEX-I-MiniPlus-V2.1-GGUF) | 我们用的 3.41bpw 量化 |
| [GitHub: DiffuSpace/Clover](https://github.com/DiffuSpace/Clover-35B-A3B-Preview) | 官方实现 |
| [SGLang PR #46927](https://github.com/sgl-project/sglang/pull/46927) | 官方自投机解码 + CUDA Graph（H200 450 tok/s） |
| [FastLLM · clover.md](https://github.com/ztxz16/fastllm/blob/master/docs/clover.md) | 最详细的第三方实现文档 |
| [DiffuSpace blog](https://diffuspace.ai/blog/clover-35b/) | 官方 benchmark（MATH500 96.6%） |

---

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `app/bd.cpp` | **核心产物**：自己实现的块扩散解码器（908 行 C++，走 llama.cpp API） |
| `app/bd_server.py` / `app/server.py` | 聊天服务（OpenAI 兼容） |
| `app/web/` | 暗色聊天界面 |
| `bench/redeploy.py` | **换服务器后第一件事**：拉二进制 + 模型 + 编译（约 8 分钟） |
| `bench/finish_todo.py` | 配置扫描器（改 `CASES` 就能批量测） |
| `bench/long_compare.py` / `long512.py` | 长文本质量对比（含「最长连续重复」指标） |
| `bench/miniplus_test.py` | 模型/参数对比 |
| `bench/build_coreset.py` | 重编 llama.cpp 强制启用 coreset（已验证无效，留档） |
| `bench/upload_bin.py` | 把编译产物传到 GitHub release |
| `bench/archive/` | 19 个一次性实验脚本（留档，不再维护） |
| `archive/` | **旧架构**（SSH 隧道 + 本地壳 + 早期部署脚本），见其中 README |
| `patches/` | 两个 llama.cpp 上游补丁（GDN fp16 for Turing、CUDA Graph 计时） |

---

## 快速开始

```bash
# 1. 新服务器上先部署（拉二进制 + 模型 + 编译 bd）
python3 bench/redeploy.py

# 2. 推荐配置（MiniPlus + b2：唯一 4/4 可靠的档位）
LD_LIBRARY_PATH=/content/cs2/build/bin:/usr/local/cuda-13.0/compat \
  /content/bd -m /content/models/clover.gguf -ngl 99 -c 2048 \
  -p "写一个快排" -n 512 --snapshot --block 2
# 24 tok/s | 1024 token: 684 词干净 | 2048 token: 1206 词干净

# 注意：-c 4096 会 OOM（MiniPlus 13.74 GiB 已占满 T4）
```

**起服务**（默认已配好 MiniPlus / b3 / -c 2048）：

```bash
python3 app/bd_server.py        # 环境变量 CLOVER_MODEL / CLOVER_BLOCK / CLOVER_CTX 可覆盖
```

---

## 性能速查

| 配置 | tok/s | 可靠性（4 提示词 × 1024 token） |
| --- | ---: | --- |
| AR（llama-server） | 39.0 | 稳定 |
| **BD `--block 2`（推荐）** | **24** | **4/4，2048 token / 1206 词仍干净** |
| BD `--block 3` | 31 | **2/4**（技术解释、故事退化成 `plain`/`ara` 循环） |
| BD `--block 8 --rep-pen 2.0` | 37.5 | 162 词后开始重复 |
| BD `--block 16 --preview` | 56.4 | 只在 <200 token 可用 |
| BD `--block 8 --s2d2` | 9.2 | 严格等于 AR 输出 |

**判断 BD 是否退化，不能用词数或 4-gram 多样性** —— `plainplainplain` 没有空格（词数极低）
且 4-gram 各不相同（多样性 1.0）。**必须用字符级周期性**：尾部 600 字里存在 k 使
`s[i]==s[i-k]` 的比例 > 0.8。

**为什么不能更快**：单次前向 37ms 是「读一遍 3.4bpw 权重并解量化」的固定开销，
**与批大小无关**。批越大每 token 越便宜（b3 = 12.3 ms/token，b8 = 6.9 ms/token），
但批越大越容易越过精度容限（质量崩）。
→ 详见 [PROJECT.md · 机制解释 §4](docs/PROJECT.md)

---

## bd.cpp 的关键开关

| 开关 | 作用 |
| --- | --- |
| `--block N` | 块大小（**3 是拐点**；4 起单调恶化） |
| `--preview` | 启用块内双向注意力（模型的设计路径）。**b16 达 75 tok/s 但输出退化**，仅适合极短输出 |
| `--snapshot` | 用快照回滚递推状态（快 4.3×，默认推荐） |
| `--steps N` | 每块固定 N 步。**已停用** —— 强制单步损害质量（512 token 时 608 词降到 292 词） |
| `--rep-pen P` | 重复惩罚。默认 0.9；**2.0 能救 b8，但 >2.0 出现数字乱码**（`hash1808090800000`） |
| `--floor F` / `--joint J` | 提交阈值（默认 joint 0.30 即最优；**收紧到 0.5 会让模型只出 23 词就停**） |
| `--s2d2` | 自投机：BD 出草稿 + AR 校验。验证器两个 bug 已修，但**只有 9 tok/s**，不如 b3 |
| `--temp T` / `--top-p P` | 采样（默认 argmax） |

完整 30 个开关 → [PROJECT.md · 仓库结构](docs/PROJECT.md)

---

## 找到的真 bug

| # | bug | 影响 |
| ---: | --- | --- |
| 1 | **预览路径从未启用**（`causal_attn` 默认 true） | 块内双向一次没跑过；修复后 b16 达 56 tok/s |
| 2 | coreset 键名不匹配（GGUF 是 `block_coreset_enabled`，代码找 `moe_` 前缀） | 1080 节点的死代码；但强制启用后质量也不变 |
| 3 | s2d2 验证器 logits 索引越界 | 验证器形同虚设，一直无条件接受整块 |
| 4 | s2d2 验证器「差一位」（比对 `blk[i]` vs `logits[i]`） | 自己预测自己，永远不匹配 |
| 5 | 6 块以上崩溃（快照没在提交后重取） | `batch has inconsistent sequence positions`；修复后 1.73× |
| 6 | 两个指标 bug（4-gram 抓不到周期循环、commit-at 默认值） | 给出虚假的「无退化」结论 |

每个 bug 的代码位置与证据 → [PROJECT.md · 找到的真 bug](docs/PROJECT.md)

---

## 硬件前提

所有数据都在 **T4（sm_75，15 GB，PCIe）** 上测的。

- **显存刚好够**：MiniPlus 13.74 GiB + KV（约 42MB）+ 计算缓冲（约 300MB）≈ 14.1 GiB。
  `-c 4096` 会 OOM，必须用 `-c 2048`。
- **T4 是 launch-bound**：一次 decode 有 5720 次 kernel launch × 4.5μs ≈ 26ms。
- **换更大的卡（24GB+）可以跑 Q4/Q5**，精度上去后块才能开大 —— 那才是真正的提速路径。

→ 为什么在这块卡上 BD 赢不了 AR：[PROJECT.md · 机制解释 §6](docs/PROJECT.md)

---

## 引用与致谢

- 模型：[DiffuSpace](https://diffuspace.ai/) / [Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)（Apache 2.0）
- 量化：[IsValorum](https://huggingface.co/IsValorum) 的 APEX-I NanoPlus / MiniPlus
- 推理引擎：[llama.cpp](https://github.com/ggml-org/llama.cpp)（commit `4838ffb`）
- 参考实现：[FastLLM](https://github.com/ztxz16/fastllm)、[CMF](https://github.com/infosave2007/cmf)
- 文献：[Fast-dLLM](https://arxiv.org/abs/2505.22618)、[SetCommit](https://arxiv.org/abs/2610.31120)、[Temporal Self-Distillation](https://huggingface.co/papers/2609.15177)
