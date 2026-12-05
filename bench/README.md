# bench/ — 测量脚本

全部在 Colab T4 上跑过。把文件内容粘贴到 notebook 的 cell 里，`Ctrl+Enter` 执行。
每个脚本都自带 server 启动、预热、测量、打印结果，不依赖外部状态。

> ⚠️ **测速前必须预热**。服务刚启动时第一发请求会慢 2~3 倍（CUDA 图 / 分配器冷启动），
> 不预热会得出完全错误的结论。所有脚本都做了预热，但你自己改的时候要注意。

> ⚠️ **不要在隧道里测速**。localhost.run 会吃掉 60% 吞吐（38→15 tok/s）。
> 所有速度结论都必须在 VM 内部测。

## `config/` — 配置扫描

| 脚本 | 做什么 | 结论 |
| --- | --- | --- |
| `sweep_bench.py` | 第一轮：`-fa` / 线程 / KV 量化 / ubatch | `-t 2` 比默认快 25% |
| `sweep2.py` | 线程细扫 + 同时量 32-token 前向 | t=2 最优（38.4 t/s） |
| `sweep3.py` | no-mmap / ctx / ub2048 | no-mmap 在 12.7GB 内存上 OOM |
| `probe_cache.py` | `cache_prompt` 是否造成固定开销 | 只多 10%，不是主因 |
| `probe_ub.py` | ubatch 对摊薄比 R 的影响 | 无影响（R 稳定 10~13） |
| `probe4.py` | 每请求地板价 + 上下文位置影响 | 4 token 也要 50ms |

## `ab/` — 成本与 A/B 对比

| 脚本 | 做什么 | 结论 |
| --- | --- | --- |
| `probe2.py` | **前向成本拟合（最重要）** | 286ms 固定 + 1.27ms/token |
| `probe_shape.py` | 同形状重复调用（验证 CUDA Graph） | 前3次 296ms → 稳态 196ms |
| `ab_fp16.py` | 旧二进制 vs fp16 GDN 补丁 | 块前向 486→267ms（1.82×） |
| `ab_top4.py` | **专家数 8 vs 4 交替 A/B** | **只快 12% → 专家读不是主因** |

## `profile/` — 剖析

| 脚本 | 做什么 | 结论 |
| --- | --- | --- |
| `profile_gpu.py` | 解码时每 0.5s 采样 nvidia-smi | GPU 58%、MEM 25.5%、57/70W |
| `nsys_prof.py` | kernel 时间分布 | 64 token 1920ms，kernel 仅 312ms |
| `ncu_prof.py` | 单 kernel 指标 | 见下方「踩过的坑」 |
| `p0_metrics.py` | ncu 采集完整指标（CSV） | 产生 `/content/ncu2.log` |
| `p0c.py` | 解析上面的 CSV（含单位换算） | 真实 DRAM 63~172 GB/s |
| `gap_analysis.py` | kernel 间空隙分布 | nsys 追踪本身会拖慢，数据不可信 |
| `sched_check.py` | `GGML_SCHED_DEBUG=2` 看切分 | splits=82，CPU_Mapped 272MB |
| `ctx_splits.py` | ctx 8192→1024 对切分的影响 | 272MB 和 82 段完全不变 |

## `build/` — 编译

| 脚本 | 做什么 | 耗时 |
| --- | --- | --- |
| `build_fp16_gdn.py` | clone + 打 fp16 补丁 + 编译 | ~40 分钟 |
| `build_graphs.py` | 加 `-DGGML_CUDA_GRAPHS=ON` 重编 + 测量 | 增量 ~2 分钟 |

## 踩过的坑（别重走）

1. **`gpu__compute_memory_throughput` 不是 DRAM 吞吐**——它是计算管线的 L1/shared 利用率。
   拿它当全局瓶颈会得出「MoE 只有 2% 内存吞吐」的错误结论。要看 `dram__throughput`。
2. **ncu CSV 的值带单位**（`byte` / `nanosecond`），不是裸数字。不换算会差 1000 倍。
3. **`--launch-count` 在没有 `--kernel-name` 过滤时是全局上限**，只会抓最前面两个 kernel。
4. **nsys 追踪本身会拖慢 kernel**（48 token 从 39 掉到 25 tok/s），空隙数据不可信。
5. **第一次测的 baseline 常常是假的**（GPU 刚跑完 ncu 还热着），A/B 必须交替做两轮。
6. **CUDA graph 是编译期开关**（`-DGGML_CUDA_GRAPHS=ON`），
   `GGML_CUDA_USE_GRAPHS` 是宏不是环境变量；运行时只能靠 `GGML_CUDA_DISABLE_GRAPHS` 关掉。

---

## `bench_bd.py` — BD 驱动统一入口（阶段 4）

替代之前散落的一次性脚本。三种模式：

```bash
python3 bench/bench_bd.py grid     # 扫 block / joint / experts
python3 bench/bench_bd.py spec     # 小模型推测解码（Qwen3-0.6B 草稿）
python3 bench/bench_bd.py deploy   # 一键部署（二进位 + 模型 + 头文件 + 编译）
```

`redeploy.py` 是部署本体（换 Colab 账号后用），`bench_bd.py deploy` 只是调它。

### 一次性脚本已删除

`joint_test / restore_timing / nsys_block / cublas_test / experts_test / graph_test`
这些是排查期的临时脚本，结论已经写进 `docs/BD-STAGE4.md`，代码不再保留
（避免下次误以为还要重跑）。

### 阶段 4 的关键结论（详见 `docs/BD-STAGE4.md`）

| 假设 | 实测 | 结论 |
| --- | --- | --- |
| 块大小能提速 | 32→8 快 1.81× | ✅ 采纳，默认 block=8 |
| 阈值能提速 | 0.95→0.80 快 1.65× | ✅ 采纳 |
| 状态回滚是瓶颈 | restore 只 19.8ms/步 | ❌ 不是 |
| MoE 专家收集是瓶颈 | 8→4 只快 15% | ❌ 不是 |
| CUDA Graph 没生效 | 关掉反而快 0.7% | ❌ 不是 |
| **MMQ kernel 不够快** | **cuBLAS 完全一样（186ms）** | ❌ **不是** |
| 小模型推测解码 | 38.0 → 16.6 tok/s | ❌ 反而慢 |
| S2D2 / 联合提交 | 快 2.2× 但输出退化 | ❌ 质量不可接受 |

**所有「换实现」的路都试过了，剩下的差距是 kernel 依赖链的延迟，不是某个 kernel 慢。**

### 阶段 4 后续：又删了 6 个一次性脚本

`bigblock / cpulogit_test / kv_test / logitk_test / refresh_test / scale_test`
—— 结论已并入 `docs/BD-STAGE4.md`，代码不保留。它们各自证明的结论：

| 脚本 | 结论 |
| --- | --- |
| `bigblock` | 大块少步（blk16/32，2~6 步）：11~17 tok/s，但输出全退化成重复 |
| `cpulogit_test` | CPU logit：优化前 54.8 ms/步，优化后 11~13 ms |
| `kv_test` | KV q8_0/f16、FA on/off 全在噪声内（178~198 ms） |
| `logitk_test` | logits 8→1 只省 5 ms（0.7 ms/个），不是瓶颈 |
| `refresh_test` | refresh 曾占 33%，改成只重编本块后降到 13% |
| `scale_test` | 1~4 个 token 的前向恒为 288 ms（延迟绑定），8/16 才摊薄 |

**保留的脚本只有 3 个**：`redeploy.py`（部署）、`bench_bd.py`（统一入口）、
`spec_test.py`（小模型推测解码，结论是「更慢」但值得留作反例）。
