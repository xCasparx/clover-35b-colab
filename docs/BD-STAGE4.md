# BD 优化 · 阶段 4（P0/P1）实测记录

日期：2026-12-05 · T4 15GB · Clover-35B-A3B 2.9bpw · `bin-t4-graphs`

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
