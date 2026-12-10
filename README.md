# Clover-35B-A3B on Colab T4

在**免费 Colab T4（15 GB）**上跑 [Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)
（MiniPlus **3.41 bit** GGUF，13.74 GB），带一个暗色聊天界面，另附**自己实现的块扩散去噪**。

不是包装脚本，是踩完全部坑之后能复现的最小集合。

---

## 一句话结论

**自回归（AR）在 T4 上是 39 tok/s**（NanoPlus 实测；MiniPlus 的 AR 基线尚未测，见 TODO）。

**块扩散（BD）当前最优：`MiniPlus (3.41bpw) + --block 3`，29~32 tok/s（AR 的 0.75~0.82x），
512 token / 1024 token 都无退化。**

**关键结论：BD 的质量瓶颈是权重精度。**
2.9bpw 的 NanoPlus 在 block=4 就崩（275 次连续重复）；
3.41bpw 的 MiniPlus 在 block=3 上 1024 token 仍干净。

完整数据、机制分析、外部对照见 **[docs/SUMMARY.md](docs/SUMMARY.md)**。

---

## 目录

| 路径 | 内容 |
| --- | --- |
| `docs/PROJECT.md` | **★ 完整项目档案**：仓库历史（248 次提交）、每个文件、全部实验、机制解释 |
| `docs/SUMMARY.md` | **完整总结**：结论、三条硬约束、两个真 bug、全部实验数据 |
| `docs/TODO.md` | **下一步**（换卡跑更高精度 / 大块提速） |
| `docs/BD-STAGE4.md` | 块扩散实验索引（NanoPlus 阶段，516 行，含所有数据与失败清单） |
| `docs/archive/BD-STAGE4-full.md` | 同一份的完整叙述版（3132 行，含当时的推理过程） |
| `docs/PERF.md` | 自回归路径的性能剖析（kernel 清单、融合分析） |
| `app/bd.cpp` | 自己实现的块扩散解码器（单文件 C++，走 llama.cpp API） |
| `app/server.py` / `bd_server.py` | 聊天服务（OpenAI 兼容） |
| `app/web/` | 暗色聊天界面 |
| `bench/redeploy.py` | **换服务器后第一件事**：拉依赖 + 模型 + 编译（约 8 分钟） |
| `bench/finish_todo.py` | 配置扫描器（改 `CASES` 就能批量测） |
| `bench/long_compare.py` | 长输出质量对比（含「最长连续重复」指标） |
| `bench/build_coreset.py` | 重编 llama.cpp 强制启用 coreset（已验证无效，留档） |
| `bench/long512.py` | 长文本对比（b2/b4/b8） |
| `bench/miniplus_test.py` | 模型/参数对比 |
| `bench/upload_bin.py` | 把编译产物传到 GitHub release |
| `bench/archive/` | 一次性实验脚本（留档，不再维护） |

---

## 快速开始

```bash
# 1. 新服务器上先部署（拉二进制 + 模型 + 编译 bd）
python3 bench/redeploy.py

# 2. 推荐配置（MiniPlus + b3）
LD_LIBRARY_PATH=/content/cs2/build/bin:/usr/local/cuda-13.0/compat \
  /content/bd -m /content/models/clover.gguf -ngl 99 -c 2048 \
  -p "写一个快排" -n 512 --snapshot --block 3
# 300 token: 31.9 tok/s | 512 token: 29.1 tok/s | 1024 token: 仍干净

# 注意：-c 4096 会 OOM（MiniPlus 13.74 GiB 已占满 T4）
```

---

## bd.cpp 的关键开关

| 开关 | 作用 |
| --- | --- |
| `--block N` | 块大小（**3 是拐点**；4 起单调恶化） |
| `--preview` | 启用块内双向注意力（模型的设计路径）。**块内会快很多（b16 达 75 tok/s）但输出退化**，仅适合极短输出 |
| `--snapshot` | 用快照回滚递推状态（快 4.3x，默认推荐） |
| `--steps N` | 每块固定 N 步。**已停用** —— 强制单步会损害质量（实测 512 token 时 608 词降到 292 词） |
| `--rep-pen P` | 重复惩罚。默认 0.9；**2.0 能救 b8，但 >2.0 会出现数字乱码**（`hash1808090800000`） |
| `--floor F` / `--joint J` | 提交阈值（默认 joint 0.30 即最优；**收紧到 0.5 会让模型只出 23 词就停**） |
| `--s2d2` | 自投机：BD 出草稿 + AR 校验。验证器两个 bug 已修（能正确工作），但**只有 9 tok/s**，不如 b3 |
| `--temp T` / `--top-p P` | 采样（默认 argmax） |

---

## 两个已知的真 bug

**1. 预览路径默认未启用**（已在 `bd.cpp` 里修）
`llama_context` 的 `causal_attn` 默认 `= (attention_type == CAUSAL)`，
不显式设置就一直是因果模式，块内双向从未生效。
证据：`--causal` 与默认输出完全相同。修复后 b16 达到 56 tok/s。

**2. coreset 键名不匹配**（未修）
GGUF 里是 `clover_moe.block_coreset_enabled`，但 `llama-arch.cpp` 找的是
`moe_block_coreset_enabled` —— 多了前缀，所以值永远读不到。
即使强制启用，实测对质量也没有帮助（见 SUMMARY 第十二节）。

---

## 硬件前提

所有数据都在 **T4（sm_75，15 GB，PCIe）** 上测的。

**单次前向 37 ms 的真因不是 launch**（CUDA Graph 只有 329 个节点），
而是「读一遍 3.4bpw 权重并解量化」的固定开销 —— **与批大小无关**。
所以批越大，每 token 越便宜：b3 = 12.3 ms/token，b8 = 6.9 ms/token。

**这意味着提速的唯一途径是增大批，而增大批会越过精度容限（质量崩）。**
这是 BD 在 T4 上的物理上限。

换到更大的卡（24GB+）可以跑 Q4/Q5，精度上去后块才能开大 —— 那才是真正的提速路径。
