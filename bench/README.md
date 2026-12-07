# bench/ — 测量与部署脚本

全部在 Colab T4 上跑过。**测速前必须预热**（第一发请求会慢 2~3 倍），
**不要在隧道里测速**（localhost.run 会吃掉 60% 吞吐）。

## 保留的脚本（5 个）

| 脚本 | 做什么 |
| --- | --- |
| `redeploy.py` | 一键部署：二进位 + 模型 + llama.cpp 头文件 + 编译 bd |
| `bench_bd.py` | 统一入口：`grid`（扫 block/joint/experts）/ `spec`（小模型推测解码）/ `deploy` |
| `blocksweep.py` | 扫块大小，输出 tok/s + ms/step + 步数分布 + capped 比例 |
| `fulltext_test.py` | **全文分 5 段检查多样性**（HEAD/TAIL 会漏掉中段崩溃）+ 编程结构检查 |
| `spec_test.py` | 小模型推测解码的对照（结论是「更慢」，留作反例） |

`config/` `ab/` `build/` `profile/` 是阶段 1~3 的历史脚本，结论在 `docs/PERF.md`，保留备查。

## 已删除的一次性脚本

结论都并入 `docs/BD-STAGE4.md`，代码不保留：

| 脚本 | 证明了什么 |
| --- | --- |
| `joint_test` / `joint2` | 联合置信度提交；block=2 下 joint 影响很小 |
| `restore_timing` | 回滚 19.8ms/步（当时以为是 160ms） |
| `nsys_block` | kernel 分布：84 次 mul_mat_q 中位 170μs |
| `cublas_test` | **MMQ 换成 cuBLAS 完全一样（186ms）** → 瓶颈不是某个 kernel |
| `experts_test` | 专家 8→4 只快 15% → MoE 收集不是主因 |
| `graph_test` | 关掉 CUDA Graph 反而快 0.7% → 192ms 不是启动开销 |
| `kv_test` | KV q8_0/f16、FA on/off 全在噪声内 |
| `logitk_test` | logits 8→1 只省 5ms（0.7ms/个），不是瓶颈 |
| `refresh_test` | refresh 曾占 33%，改 O(block) 后降到 13% |
| `scale_test` | 1~4 个 token 的前向恒为 288ms（延迟绑定） |
| `bigblock` | 大块少步 11~17 tok/s 但输出全退化成重复 |
| `cpulogit_test` | CPU logit：54.8 → 11~13ms |
| `onestep` / `floor_test` | 强制一步定稿 25 tok/s 但质量崩；置信度保护拦不住重复 |
| `adaptive_test` | block=8 时 0/32 块撞上限 → Adaptive Step 无对象 |

## ⚠️ 测试脚本的两个坑（都踩过）

1. **用哪个二进制**：`/content/bds` 是旧构建，默认参数可能已变。
   传参要显式写全（如 `--commit-at 99`），否则会得到假的「更快」结果。
2. **prompt 里的反引号/引号**：`-p "写一个 `foo()` 函数"` 会被 shell 当命令替换，
   prompt 被截断。**用参数列表 `subprocess.run([...])`，不要 `shell=True`。**

## 质量指标

**不要用「最长连续重复 4-gram」**——它抓不到 `a b a b` 这种周期循环
（实测把 `name name lighthouse` 的循环判成 0.003）。

用 **4-gram 多样性** = `去重数 / 总数`：正常文本 ≈ 1.000，循环退化会明显偏低。
并且**要分段看**（5 段），全局平均值会掩盖中段崩溃。

## 阶段 5 的关键提醒

**剖析必须分阶段。** 用 `-n 1` 做 nsys 会把 prefill 和 decode 混在一起，
得到完全错误的 kernel 排名（我就是这么错了一轮）。

**decode 阶段的真相**：GPU 只占 6%，94% 在 CPU。所以
- 不要优化 kernel —— 它们已经接近带宽理论值
- 要看 API 调用数（`cudaLaunchKernel` / `cudaMemcpyAsync`）
- `GGML_CUDA_DISABLE_GRAPHS=1` 反而更快（图在反复重捕获）

**测速前先确认二进制是最新的**：踩过两次「用旧二进制得出假加速」的坑。
