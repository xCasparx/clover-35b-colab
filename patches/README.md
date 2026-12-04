# GDN fp16 / Turing patch

让 `gated-delta-net-mma.cu`（分块并行 + tensor core 的 GDN 内核）在 **Turing（sm_75，如 T4）**
上可用。上游把这条快路径限制在 Ampere/Ada/Blackwell，Turing 永远走串行 `ar` 路径。

## 改了什么

1. **bf16 → fp16**：上游硬编码 `nv_bfloat16`，而 Turing 没有 bf16 tensor core。
   `mma.cuh` 里的 `half2` tile 本来就有 Turing fallback（`m16n8k8 × 2` 代替 `m16n8k16`），
   所以把类型换成 fp16 即可，算法不变。
2. **架构判断**：`ampere_mma_available()` → `turing_mma_available()`，白名单加 `GGML_CUDA_CC_TURING`。
3. **块大小门槛**：`a.n_tokens < 64` → `< 16`，让 32-token 的扩散块也能走这条路径
   （内核本身用 `valid = min(C, n_tokens - t0)` 处理不满一块的情况）。

## 实测（Colab T4，Clover-35B-A3B 12.56GB）

| | fwd32 | fwd112 | 解码 |
| --- | ---: | ---: | ---: |
| 原版（bf16 串行） | 486 ms | 501 ms | 39.0 t/s |
| 打完补丁（fp16 分块） | **267 ms** | 526 ms | 39.3 t/s |

- 32-token 块前向 **1.82×**（486 → 267 ms）
- 解码不受影响（单 token 本来就走串行路径）
- 112 token 略慢（526 vs 501），Turing 的 mma fallback 在长序列上被抵消

## 注意

- 编译时间会显著变长（fp16 模板在 sm_75 上的实例化更多），T4 上约 40 分钟。
- fp16 的数值范围比 bf16 小，但这套代码本身做了 hi/lo 拆分，实测输出正常。
- 这个补丁**不能**让块扩散跑赢 AR：块前向仍要 267ms，而 AR 32 个 token 只要 822ms，
  BD 每块需要 K+1 次前向（K=8 时 9 次）。原因见 `docs/PERF.md`：**MoE 的专家读取不随批量摊薄**。

## 直接用现成的

已经编好并发布：**[`bin-t4-fp16`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4-fp16)**（48.5 MB）
—— T4 上编的 `llama-server` + 共享库，含本补丁。

```bash
curl -L -o bin.tgz https://github.com/xCasparx/clover-35b-colab/releases/download/bin-t4-fp16/clover-bin-t4-fp16.tar.gz
mkdir -p build/bin && tar xzf bin.tgz -C build/bin
```

⚠️ **只在 Turing（T4/T2000 等 sm_75）上用这个版本**。Ampere/Ada（A100/L4/4090）请用
[`bin-t4`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4) 或自己编——
那边的 bf16 原生路径更快，改成 fp16 反而慢。

## 手动应用

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 4838ffb0c8ade92f34d9157deea38d92758ab824
git apply /path/to/0001-gdn-fp16-turing.patch
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target llama-server
```
