# Clover-35B-A3B on Colab T4

在**免费 Colab T4（16 GB）**上跑 [Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)
（2.9 bit GGUF，12.56 GB），带一个暗色聊天界面，另附**自己实现的块扩散去噪**。

不是包装脚本，是踩完全部坑之后能复现的最小集合。

---

## 一句话结论

**自回归（AR）在 T4 上是 39 tok/s。**

**块扩散（BD）最佳可靠配置是 `--block 16 --preview --s2d2`：29.9 tok/s，400 token 无退化**
（质量由 AR 验证器保证）。比基线快 16%，是 AR 的 0.77x。

**BD 能跑到 56 tok/s（1.44x AR）但只在短输出（<200 token）上可靠。**

完整数据、机制分析、外部对照见 **[docs/SUMMARY.md](docs/SUMMARY.md)**。

---

## 目录

| 路径 | 内容 |
| --- | --- |
| `docs/SUMMARY.md` | **完整总结**：结论、三条硬约束、两个真 bug、全部实验数据 |
| `docs/TODO.md` | **明天要做的两件事**（coreset 验证 / 长输出乱码排查） |
| `docs/BD-STAGE4.md` | 块扩散的逐阶段实验记录（1~16 阶段，含所有失败尝试） |
| `docs/PERF.md` | 自回归路径的性能剖析（kernel 清单、融合分析） |
| `app/bd.cpp` | 自己实现的块扩散解码器（单文件 C++，走 llama.cpp API） |
| `app/server.py` / `bd_server.py` | 聊天服务（OpenAI 兼容） |
| `app/web/` | 暗色聊天界面 |
| `bench/redeploy.py` | **换服务器后第一件事**：拉依赖 + 模型 + 编译（约 8 分钟） |
| `bench/finish_todo.py` | 配置扫描器（改 `CASES` 就能批量测） |
| `bench/long_compare.py` | 长输出质量对比（含「最长连续重复」指标） |
| `bench/build_coreset.py` | 重编 llama.cpp 强制启用 coreset（任务 1） |
| `bench/upload_bin.py` | 把编译产物传到 GitHub release |
| `bench/archive/` | 一次性实验脚本（留档，不再维护） |

---

## 快速开始

```bash
# 1. 新服务器上先部署（拉二进制 + 模型 + 编译 bd）
python3 bench/redeploy.py

# 2. 推荐配置：preview 草稿 + AR 验证（质量构造性保证）
LD_LIBRARY_PATH=/content/cs2/build/bin:/usr/local/cuda-13.0/compat \
  /content/bd -m /content/models/clover.gguf -ngl 99 -c 4096 \
  -p "写一个快排" -n 400 --snapshot --block 16 --preview --s2d2
# 29.9 tok/s，400 token 无退化

# 3. 最稳（纯因果，不用验证器）
  ... --snapshot --block 2
# 25.7 tok/s

# 4. 短输出极速（<200 token，无验证）
  ... --snapshot --block 16 --preview
# 56.4 tok/s = AR 的 1.44x
```

---

## bd.cpp 的关键开关

| 开关 | 作用 |
| --- | --- |
| `--block N` | 块大小（2 是质量安全线；16 配 `--preview` 最快） |
| `--preview` | **启用块内双向注意力**（模型的设计路径，默认是因果） |
| `--snapshot` | 用快照回滚递推状态（快 4.3x，默认推荐） |
| `--steps N` | 每块固定 N 步（`--block 2 --steps 1` 是 28.6 tok/s） |
| `--floor F` / `--joint J` | 提交阈值（官方是 `--floor 0.95 --joint 1.0`） |
| `--rep-pen P` | 重复惩罚（默认 0.9） |
| `--s2d2` | 自投机：BD 出草稿 + AR 校验 |
| `--temp T` / `--top-p P` | 采样（默认 argmax） |

---

## 两个已知的真 bug

**1. 预览路径默认未启用**（已在 `bd.cpp` 里修）
`llama_context` 的 `causal_attn` 默认 `= (attention_type == CAUSAL)`，
不显式设置就一直是因果模式，块内双向从未生效。
证据：`--causal` 与默认输出完全相同。修复后 b16 达到 56 tok/s。

**2. coreset 是死代码**（未修，见 `docs/TODO.md`）
`LLM_KV_CLOVER_CORESET_ENABLED` 只定义了键名，`llama-model.cpp` 从不读取，
所以 `build_clover_coreset`（1080 节点，占整图 21%）永远不执行。

---

## 硬件前提

所有数据都在 **T4（sm_75，15 GB，PCIe）** 上测的。T4 是 **launch-bound**：
一次 decode 有 5720 次 kernel launch，×4.5 μs ≈ 26 ms —— 正好等于 AR 每 token 的耗时。

换到 launch 便宜、GPU 更强的新卡（L4/A100/H200），BD 的相对优势会显现
（官方在 H200 上是 450 tok/s；SGLang 用 CUDA Graph 实现）。
**在 T4 上不要指望 BD 超过 AR。**
