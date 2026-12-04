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
