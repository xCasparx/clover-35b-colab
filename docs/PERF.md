# 性能实测记录（T4 · Clover-35B-A3B · llama.cpp 4838ffb）

所有数字都在这台免费 Colab T4（15GB）上实测，模型 = `Clover-35B-A3B-Preview.APEX-I-NanoPlus-V2.1.gguf`（12.56 GB，2.9 bpw）。
测量方式：`llama-server` 的 `/completion` 返回的 `timings`（服务端计时，不含网络）。

> ⚠️ **所有测量必须先预热**。服务刚启动时第一发请求会慢 2~3 倍（CUDA 图/分配器冷启动），
> 不预热会得出完全错误的结论（我一开始就被坑过：29 token 前向 441ms vs 实际 327ms）。

---

## 一、最快的配置

| 配置 | 生成速度 |
| --- | ---: |
| 默认 `-t $(nproc)`（8） | 31.7 tok/s |
| `-t 16` | 26.4 |
| `-t 3` | 34.7 |
| `-t 4` | 36.0 |
| `-t 1` | 37.8 |
| **`-t 2` + `-ctk q8_0 -ctv q8_0` + `-ub 1024`** | **38.4 ~ 40.9** |
| 同上 + `-ub 2048` | 39.9 |
| 同上 + `-c 2048` | 41.4 |

**结论：`-t 2` 比默认快 25~30%。线程越多越慢**（CPU 线程在 GPU 推理里只增加竞争）。

其他开关：

| 开关 | 结果 |
| --- | --- |
| `--no-mmap` | **失败** —— 12.5GB 模型塞不进 Colab 的 12.7GB 内存 |
| `-fa off` | **不可用** —— 返回异常结果 |
| `-np 4 --cont-batching`（4 路并发） | 39.7 tok/s **聚合**（单流 38.3）→ **并发几乎零收益** |
| `GGML_CUDA_USE_GRAPHS=1` | 37.8（无变化） |
| `GGML_CUDA_GRAPHS=1` | 37.4（无变化） |
| `-ub` 32/64/128/256/512/1024 | R 值稳定在 10~13，**无影响** |

---

## 二、前向成本分解（决定 BD 可行性的关键数据）

充分预热后，不同 prompt 长度的服务端耗时（`-ub 64`）：

```
ntok    prompt_ms
   4        50      ← 每请求地板价
   7       152
  13       225
  27       237
  57       310
 112       387
 221       538
 437      1098
 863      1272
```

线性拟合：**`前向 ≈ 286 ms（固定） + 1.27 ms × token`**

| 量 | 值 |
| --- | ---: |
| AR 单步解码 | **25.7 ms**（38.9 tok/s） |
| 32-token 前向 | **327 ms** |
| **R = 前向 / 单步** | **12.7** |
| 每请求地板（4 token） | 50 ms |

### 这张表说明什么

1. **前向的固定成本 286ms 是单步解码的 11 倍** —— 批量根本不省钱。
2. 批量摊薄只有 `327/(32×25.7) = 0.40`，也就是**批量 32 token 只省 2.5 倍**，理想应该是接近 32 倍。
3. **每请求有 50ms 地板价** —— 哪怕只处理 4 个 token。

---

## 三、块扩散（BD）在 T4 上是否可行：**否**

BD 一块需要 `K+1` 次前向（K 次 preview + 1 次因果提交），要赢 AR：

```
(K+1) × 327 ms  <  32 × 25.7 ms = 822 ms
        →  K+1 < 2.5  →  K ≤ 1
```

而实测质量门槛（8GB 机器，2026-11）：**K=4 才「基本正确」，K=8 才「完美」**。

| K | BD 每块 | 相对 AR | 质量 |
| ---: | ---: | ---: | --- |
| 1 | 654 ms | 1.26× | 垃圾 |
| 4 | 1635 ms | 0.50× | 基本正确 |
| 8 | 2943 ms | 0.28× | 完美 |

**结论：T4 比 8GB 机器更绝望（R=12.7 vs 4.9）。换大显存解决不了这个问题，
因为瓶颈不是显存，是每次前向的固定开销。**

---

## 四、瓶颈在哪

```
理论下限（3B 激活 × 2.9bpw ≈ 1.1GB ÷ 320GB/s） = 3.4 ms/token → 290 tok/s
实测                                             = 25.7 ms/token →  39 tok/s
效率                                             = 13%
```

两个决定性观察：

1. **4 路并发聚合吞吐 = 单流**（39.7 vs 38.3）。如果瓶颈是带宽，并发应该接近 4×。
   所以**不是带宽瓶颈，是 GPU 已经被某种串行/低占用率的东西占满了**。
2. **CUDA 图、ubatch、并发都不影响** → 不是调度开销。

最可能的解释：**GDN（gated delta net，30/40 层）的递推扫描是逐 token 串行的**。
这类线性注意力需要 chunked parallel scan 才能并行化，naive 实现只能一个 token 一个 token 地推。

如果这个判断成立，那么：

| 修什么 | 预期收益 |
| --- | --- |
| GDN 换成分块并行扫描（chunked scan） | 前向固定成本 286ms → 几十 ms，**同时解锁 BD** |
| MoE 专家 gather 合并 + 预取 | AR +50~100% |
| 更低比特（2.9 → 2.4bpw） | AR +17%（要重新量化） |

---

## 四点五、GDN fp16 补丁（Turing）

上游把分块并行 + tensor core 的 GDN 内核限制在 Ampere+（`select_gdn_mma_path` 里的架构白名单），
Turing 永远走串行 `ar` 路径。`patches/0001-gdn-fp16-turing.patch` 把它打开：

| | fwd32 | fwd112 | 解码 |
| --- | ---: | ---: | ---: |
| 原版（bf16 串行） | 486 ms | 501 ms | 39.0 t/s |
| 补丁后（fp16 分块） | **267 ms** | 526 ms | 39.3 t/s |

32-token 块前向 **1.82×**；解码不变（单 token 本来就走串行路径）。
现成二进制见 [`bin-t4-fp16`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4-fp16)。

**但它救不了 BD**：块前向 267ms 仍是 AR 单步的 10.5 倍，而 BD 每块要 K+1 次前向。


### CUDA Graph（`-DGGML_CUDA_GRAPHS=ON`）

llama.cpp 的 CUDA Graph 要求 **Volta(sm_70) 以上**，T4 支持。但它是**编译期开关**，
不是环境变量（`GGML_CUDA_USE_GRAPHS` 是宏，运行时只能靠 `GGML_CUDA_DISABLE_GRAPHS` 关掉）。

关键：**图是在同一形状第二次调用时才捕获**，所以只有「反复跑相同 token 数」才吃得到。

固定 26-token prompt 重复 10 次（`cache_prompt=false`）：

```
前 3 次中位  296 ms
后 5 次中位  196 ms     ← -34%
```

| | fwd32 | fwd112 | 解码 |
| --- | ---: | ---: | ---: |
| 无图（fp16） | 267 ms | 526 ms | 39.3 t/s |
| 有图（稳态） | **~196-213 ms** | 499 ms | 39.2 t/s |

- 摊薄后：边际 **2.88 ms/token**，固定 **176 ms**
- 解码无变化（单 token 形状固定，本来就已经吃到图）
- **对 BD 是实打实的收益**：每一步都是 32 token 同形状，从第 3 步起都走图

现成二进制：[`bin-t4-graphs`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4-graphs)

## 五、复现方法

仓库里的 `probe*.py` / `sweep*.py` 都可以直接在 Colab 里跑（粘贴到 cell，Ctrl+Enter）：

| 脚本 | 用途 |
| --- | --- |
| `sweep_bench.py` | 第一轮：fa/线程/kv/ub 开关扫描 |
| `sweep2.py` | 线程细扫 + 同时量 32-token 前向 |
| `sweep3.py` | no-mmap / ctx / ub 2048 |
| `probe_cache.py` | 验证 `cache_prompt` 是否造成固定开销（结论：只有 10%） |
| `probe2.py` | **预热后的前向成本拟合（最重要）** |
| `probe_ub.py` | ubatch 对 R 的影响（结论：无） |
| `probe4.py` | 每请求地板价 + 上下文位置的影响 |
| `probe5.py` | 并发 / CUDA 图 / 单流对比 |

---

## 六、隧道对速度的影响（别用隧道测速）

| 路径 | 实测 |
| --- | ---: |
| Colab 本机直连 | 38~41 tok/s |
| 经 localhost.run 隧道 | 14~16 tok/s |

**隧道会吃掉 60% 的吞吐。** 任何速度结论都必须在 VM 内部测。

另外：**trycloudflare 对 Colab 的 IP 限流**（`429 Tunnelstore request failed`），
localhost.run 更稳定（连续 3 次 200 vs trycloudflare 的 200/000/200）。
