# 下一步（2026-12-10 收尾时的状态）

> 新服务器第一件事：`python3 bench/redeploy.py`（约 8 分钟，会下 MiniPlus）

---

## 当前最优配置（已写进服务默认）

```bash
bd -m clover.gguf -ngl 99 -c 2048 --snapshot --block 3
# 300 token: 31.9 tok/s | 512 token: 29.1 tok/s | 1024 token: 仍干净
```

- 模型：MiniPlus **3.41 bpw**（13.74 GiB）
- 上下文：**2048**（4096 会 OOM）
- CUDA Graph：**开**（服务默认就是开的，bench 脚本里已清理掉手动禁用）

---

## 已经走到头的事（不要再试）

| 方向 | 结论 |
| --- | --- |
| bonus（块首放真实 token） | 无效（只让 1/N 个位置受益） |
| coreset（整块共享专家） | 无效（强制启用后质量不变） |
| preview（块内双向） | 快但退化，且小块的 history bias 会失真 |
| s2d2（AR 验证） | 验证器两个 bug 已修，但 9 tok/s，不如基线 |
| 每 N 块刷新 | **慢 7 倍**（状态不干净 -> 步数暴涨） |
| 流水线 / no-refresh | 输出垃圾或慢 5 倍 |
| CUDA Graph | 一直在工作，只 +2% |
| `-fa off` / `-ub` / `-c` | 完全无变化 |
| 收紧阈值（joint/floor） | 模型只输出 23 词就停，还带数字乱码 |
| 加强惩罚（rep-pen > 2.0） | 出现数字乱码（`hash1808090800000`） |

---

## 真正的下一步：换卡

**单次前向 37 ms 是「读一遍 3.4bpw 权重」的固定开销，与批大小无关。**
**批越大每 token 越便宜（b3=12.3ms、b8=6.9ms），但批越大越容易越过精度容限。**

**所以在 T4 上，速度和质量的乘积已经到顶。要真正提速，必须：**

1. **更大的卡（24GB+）** —— 能跑 Q4_K/Q5_K（20~24GB），精度上去后块才能开大
2. **或者** 用官方路径：SGLang + H200（官方 450 tok/s）

**在 T4 上能做的只剩打磨：**

1. **补测 MiniPlus 的 AR 基线**（`--block 1` 或 llama-server）
   —— 现在 README 里的「BD 0.75~0.82x AR」是拿 MiniPlus 的 BD 比 NanoPlus 的 AR，
   属于跨模型比较，**偏保守但不严谨**。补测后才知道真实比值。
2. 用 `long_compare.py` 对更多提示词做质量回归（现在只测了一个提示词）
3. 试 `--block 3` 配 `--rep-pen` 1.0~1.2 微调
4. 把 `--serve` 模式跑通并压测（多轮对话的增量 prefill）

---

## 已知未修

**coreset 键名不匹配**：GGUF 里是 `clover_moe.block_coreset_enabled`，
`llama-arch.cpp:266` 找的是 `moe_block_coreset_enabled`。即使修好也对质量无帮助（已实测）。
