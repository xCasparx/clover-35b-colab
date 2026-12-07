# Clover-35B-A3B on Colab T4

在**免费 Colab T4（16 GB）**上跑 [Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)
（2.9 bit GGUF，12.56 GB），配一个本机的暗色聊天界面，另附**自己实现的区块扩散去噪**。

不是包装脚本，是踩完全部坑之后能复现的最小集合。


---

## 性能结论（2026-12-05 实测，已封闭）

**自回归在 T4 上的现实上限是 39~41 tok/s**（本轮从 31.7 提到 40.9，**+29%**；
块前向快了 **1.82×**）。

**块扩散（BD）另有一条线**：从 2.19 提到 24.9 tok/s（11.4×），是自回归的 **0.64×**。
差距的成因见下文「区块扩散（BD）现状」——不是算法问题，是 llama.cpp 的调度开销。

**最快的启动参数：**

```bash
llama-server -m clover.gguf -ngl 99 -c 8192 --jinja \
  -fa on -ctk q8_0 -ctv q8_0 -t 2
```

`-t 2` 比默认的 `-t $(nproc)` 快 **25~29%**（线程越多越慢）。

**三个预编译包（按显卡选）：**

| release | 适用 | 说明 |
| --- | --- | --- |
| [`bin-t4`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4) | Ampere/Ada | 上游原版 |
| [`bin-t4-fp16`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4-fp16) | Turing | fp16 GDN 补丁，块前向 1.82× |
| [`bin-t4-graphs`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4-graphs) | Turing，**推荐** | 再加 CUDA Graph，同形状重复 -34% |

**块扩散的定位**：MoE 的批量摊薄受专家多样性限制（32 token 期望命中 68/256 个专家 → 摊薄 3.7×），
所以**大块**的 BD 确实不划算（block=32 只有 5.8 tok/s）。但**小块**不同：block=2 时块内联合歧义小、
一步即可定稿，反而跑到 19.6 tok/s（见下文「区块扩散现状」）。

**为什么调参到此为止**：解码是**延迟绑定**——读取量减半只快 12%、GPU util 58%、
算力占用 0.4%、graph launch 只占 3%。唯一有量级收益的方向是算子融合，要重写 ggml 的 CUDA 图。

完整数据、逐项排除、以及**踩过的坑**见 [`docs/PERF.md`](docs/PERF.md) 与 [`bench/README.md`](bench/README.md)。

---

## 它能做到什么

| 能力 | 状态 | 速度（T4） |
| --- | --- | --- |
| 自回归对话（llama.cpp） | 可用 | **39–41 tok/s**（最优配置，见下） |
| 区块扩散去噪（自己写的 BD 驱动） | 可用 | **24.9 tok/s**（0.64× AR） |
| 流式输出 + 思考过程折叠 | 可用 | — |
| 生成 HTML → 右侧实时预览 | 可用 | — |
| 官方 SGLang 双模式（BD + 自推测） | ❌ 需 80 GB GPU | — |

---

## 为什么不能直接用官方的东西

这颗模型的部署有三层坑，每一层都卡过人：

**1. GGUF 只有作者分支能读。**
master 已合并 `clover_moe`（PR #31306），但它只建 733 个张量，而这颗 GGUF 有 853 个
（多出 120 个 `ssm_bd_*` / `conv1d.weight_right` 的 block-diffusion 张量）。
直接报 `wrong number of tensors; expected 853, got 733`。
把 BD 张量剥掉能让它载入，但**输出是乱码** —— 所以必须用作者的 `4838ffb`。

**2. T4 是 sm_75，作者只编了 sm_80+。**
其 `BUILD_INFO.json` 里 `cuda_archs = "80;86;89;90"`，T4 用不了预编译包，只能自己按架构编。

**3. 编译在 2 核 VM 上会跑到天荒地老。**
`ggml-cuda/template-instances/*.cu` 用 -O3 编要好几小时。降到 `-O1` 后约 1 小时，
推理速度几乎无感（见 `setup_colab.py` 里的 `CLOVER_FAST_INST` 补丁）。

另外两个小坑：
- Colab 的 **8080 被它自己的 node 服务占用** → llama-server 必须跑 8888
- 运行时缺 `libcuda.so.1` → `LD_LIBRARY_PATH` 要加 `/usr/local/cuda-13.0/compat`

---

## 快速开始

### 最快：预编译二进制（约 5 分钟）

**已经发布**（两个版本，按显卡选）：

| release | 适用 | 说明 |
| --- | --- | --- |
| [`bin-t4`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4) | 通用 | 上游原版，Ampere/Ada 首选 |
| [`bin-t4-fp16`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4-fp16) | **Turing（T4 等）** | 打了 `patches/0001-gdn-fp16-turing.patch`，32-token 块前向快 1.82× |
| [`bin-t4-graphs`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4-graphs) | **Turing，推荐** | 同上 + CUDA Graph，同形状重复调用再快 34%（296→196ms） |

原始说明：[`bin-t4`](https://github.com/xCasparx/clover-35b-colab/releases/tag/bin-t4)
—— 48.7 MB，在 Kaggle T4（cc 7.5）上编出来的 `llama-server` + 共享库。
`setup_colab.py` / `kaggle_clover.ipynb` 都会优先拉它，拉到就跳过一小时编译。


`setup_colab.py` 会**先尝试下载预编译包**（仓库的 `bin-t4` release，约 60 MB），
下载成功就跳过编译，整条流程只剩「下载 12.5 GB 模型 + 起服务」。
下载不到才回落到自己编译（约 1 小时）。

### 方式 A：Colab 网页（推荐，最省事）

把 `colab/clover_colab.ipynb` 上传到 [colab.research.google.com](https://colab.research.google.com)，
运行时选 **T4 GPU**，然后从头跑到尾。约 1 小时（编译占绝大部分），跑完会打印本机可用的地址。

### 方式 B：命令行（colab CLI）

```bash
pip install google-colab-cli
colab new -s clover --gpu T4
colab exec -s clover -f colab/setup_colab.py     # 后台部署，约 1 小时
colab exec -s clover -f colab/status_colab.py    # 随时看进度
```

### 然后接上本机界面

```bash
cd app && ./start.sh
```

`start.sh` 会：建 SSH 隧道（断线自动重连）→ 起本地壳 → 开一个独立窗口。

---

## 自己实现的区块扩散去噪

官方 `llama-diffusion-cli` 不认 `clover_moe`（`llm_arch_is_diffusion()` 白名单里没有），
而且它每步重喂整段序列的做法与 Clover 的 GDN 递推状态冲突。
所以 `app/bd.cpp`（约 500 行 C++，直接调 libllama）重写了一遍：

1. prompt 做一次 causal prefill
2. 每块 32 个位置填 `mask_token_id=151669`，循环：
   - `llama_memory_seq_rm` 回滚 KV/GDN 状态到块起点
   - 整块前向 → 屏蔽 mask token → 贪心 argmax → softmax 置信度
   - 置信度 > 0.95 的位置提交（至少提交最自信的一个）
   - 直到整块定稿
3. 定稿的块再前向一次写进 cache，进下一块

**关键开关**：`llama_context_params.n_rs_seq` 默认是 0（等于关闭状态回滚），
必须设成 ≥ 块大小，否则 `seq_rm` 静默失败、报「位置不一致」。

**关键坑（比 `n_rs_seq` 更隐蔽）**：一开始我用 `llama_memory_seq_rm` 把块从 KV/GDN 状态里回滚，
`n_rs_seq` 也打开了、返回值也是 true，但**解码会失败或状态被污染**——表现是长回答疯狂重复
（「回归回归回归…」）。混合 GDN 的递推状态没法可靠地部分回滚。

最后改成**每步清空状态、整段重放**（`llama_memory_clear` + 把 prefix+block 一起 decode），
也就是原厂注释里说的 clean-state 语义。质量立刻正常，代价是每步重编前缀，速度降到 2–3 tok/s。

**一个被我自己带偏的弯路**：我一度以为缺的是原厂的 `attention_mask=valid`。
回去逐行读 `modeling_clover_moe.py::generate` 才发现 `valid` 从创建起就是
`torch.ones_like(block)` 且**再没被修改过**——它只是标准的 padding 遮罩，
原厂并没有遮「未定稿的位置」。所以这条路是死的，别照着改。

编译：

```bash
g++ -O3 -march=native -std=c++17 bd.cpp \
    -I/content/cs2/include -I/content/cs2/ggml/include \
    -L/content/cs2/build/bin -lllama -lggml -lggml-base \
    -Wl,-rpath,/content/cs2/build/bin -o /content/bd
```

用法：

```bash
# 单次
LD_LIBRARY_PATH=/content/cs2/build/bin:/usr/local/cuda-13.0/compat \
  /content/bd -m /content/models/clover.gguf -p "用一句话介绍你自己" -n 256

# 常驻（stdin 读 prompt，stdout 回一行 JSON）
/content/bd -m /content/models/clover.gguf --serve
```

---

## 试过的加速方案（都没成，记录一下）

**1. 状态快照代替重放**（`--snapshot` / `--ondevice`）
用 `llama_state_seq_get_data/set_data` 存下「块之前的干净状态」，每步只还原+跑块。
速度 3.2–3.4 tok/s（比 2.0 快约 1.6 倍），但**第二块开始质量崩坏**。
原因推测：混合 GDN 的递推状态没有被完整地存/取（KV 回来了，SSM 状态没回来）。
`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` 也一样。

**2. 降低置信度阈值**（0.95 → 0.7 / 0.5）
0.7 几乎没省步数（141 vs 149）；0.5 步数减半（85 步，3.4 tok/s），但输出退化成
「2222222…」。2.9-bit 量化下置信度普遍偏低，这个旋钮不可用。

**3. S2D2 自推测解码**（[论文](https://huggingface.co/papers/2603.25702)，`--s2d2`）
思路很对：块扩散当 drafter，block_size=1 的自回归当 verifier，一次前向就能校验整块。
已实现（`--s2d2 --draft-steps N`）。实测 **0.24 tok/s，每块只被接受 1 个 token**：
drafter 跑 6 步（阈值 0.5）时第一个 token 就和 AR 贪心不一致，验证据此截断。
根因是这台机器上 drafter 太弱——验证成本和去噪一步成本相同，accept 必须远大于
draft 步数才划算，量化模型给不了这个条件。

**4. OBA / One Block Ahead**（[论文](https://arxiv.org/abs/2610.19510)）—— 没做
它要把「下一块的 token + 采样器状态（self-conditioning、去噪时间）」一起流水线推进，
报告收益只有 +16% 吞吐；而 Clover 的采样器没有 self-conditioning 状态，
且与「每步整段重放」的实现直接冲突。投入产出不划算。

## Kaggle 也支持（单 T4）

`colab/kaggle_clover.ipynb` 是给 Kaggle 的版本。两个额外的坑：

1. **Kaggle 的 8888 是 Jupyter 自己的端口**，llama-server 必须换（用 **8000**），
   否则 cloudflared 会把 Jupyter 界面当成模型服务暴露出去。
2. **编译挂 `-lCUDA::cuda_driver`**：Kaggle 没有 driver stub，CMake 把 target 名当字面串
   丢给 ld。加 `-DGGML_CUDA_NO_VMM=ON` 即可（notebook 里内置了自动重试）。
3. Kaggle 没有 SSH，用 `cloudflared tunnel --url http://127.0.0.1:8000` 暴露；
   本机用 `app/remote.sh <url>` 接（`server.py` 已支持 https 上游）。

## 性能实测

`docs/PERF.md` 记录了 T4 上的完整基准：最快配置（`-t 2` + KV q8_0，**+25~30%**）、
前向成本分解（286ms 固定 + 1.27ms/token）、以及**为什么块扩散在这套引擎上不可行**（R=12.7）。
复现脚本在 `bench/`。

## 两种模式怎么切

T4 只有 16 GB，模型 12.3 GB —— AR 和 BD 不能同时驻留，所以按需切换（各约 60 s 加载）：

- 界面输入框的「**擴散去噪**」按钮：打开走 BD，关掉自动把 AR 拉回来
- 手动：`curl -X POST localhost:8787/api/mode -d '{"mode":"bd"}'`

---

## 目录

```
colab/
  setup_colab.py   在 Colab 上完整部署（clone 4838ffb → 打 -O1 补丁 → 编译 → 下载模型 → 起服务）
  bd.cpp           区块扩散去噪驱动（自己写的）
  bd_server.py     VM 端 BD 服务 + AR/BD 后端切换
  serve_colab.py   单独重启 llama-server
  status_colab.py  看远端日志与健康状态
  clover_colab.ipynb  Colab 网页版一键脚本
app/
  server.py        本机壳：静态服务 + 流式代理 + 健康检查
  start.sh         隧道守护 + 起服务 + 开窗口
  web/             界面（零依赖，手写 markdown / 语法高亮 / 流式渲染）
```

## 许可证

模型权重遵循其 Apache-2.0 许可，且**不包含在本仓库中**。

---

## 区块扩散（BD）现状

自研驱动 `app/bd.cpp`（约 500 行，直连 llama.cpp API）。**能用，长文也正常，但仍慢于 AR。**

```bash
/content/bd -m clover.gguf -ngl 99 -c 4096 \
  --snapshot --block 2 --joint 0.50
```

| block | 512 token 吞吐 | 步/token | 4-gram 多样性 |
| ---: | ---: | ---: | ---: |
| **2** | **24.9 tok/s** | 0.50 | **1.000** |
| 4 | 15.9 tok/s | 1.00 | 1.000 |
| 8 | 12.3 tok/s | 0.88 | 1.000 |
| 16 | 10.0 tok/s | 1.00 | 退化 |
| AR（对照） | 39 tok/s | 1.00 | — |

质量实测（block=2）：512 token 2186 字、1536 token 6144 字，两档的 5 段多样性全为 1.000；
提速到 24.9 tok/s 之后复验 512 token：405 词、多样性 1.0、结尾连贯；
Python 编程任务输出结构完整（docstring / 示例 / `if __name__`）。
**注意**：这模型思考很长，`-n` 建议 ≥1000 才能看到正文。

### 稳定性保护

| 机制 | 默认 | 作用 |
| --- | --- | --- |
| 位置断言 | 开 | 每块校验 KV 位置与已提交 token 数一致，不一致立即告警（这类错误不会崩，只会静默变慢） |
| `--rep-guard K` | 关 | 尾部短周期重复时回滚该块、加倍步数重做。重复是**自我强化 + 高置信度**的，只能靠 token 序列发现 |

```bash
# 长文建议打开重复守卫
/content/bd -m clover.gguf -ngl 99 -c 4096 \
  --snapshot --block 2 --joint 0.50 --rep-guard 16
```

### 成本模型

```
每 token 成本 = (步数/块 + 1/块) × 单次前向
             = (7.4 + 1) / 8 × 65 ms ≈ 68 ms/token
```

**「+1」是 refresh**：每块定稿后要用定稿 token 重跑一次块，保证状态一致。
8 个 token 的块要付 8.4 次前向，这是 BD 的结构性开销。

**关键：步/token 随块大小变化** —— 块越小，块内联合歧义越小，一步能定稿的 token 比例越高。
block=8 需要 0.88 步/token，block=2 只需 0.50。所以小块的「步数优势」压过了「前向摊薄劣势」。

### 阶段 4/5 做了什么（2.19 → 24.9 tok/s，n=128；n=256 是 23.9）

| 改动 | 效果 |
| --- | ---: |
| 崩溃修复（快照刷新时机） | 1.73× |
| 部分状态回滚（`PARTIAL_ONLY` + `seq_rm`） | +5% |
| 提交规则改成联合置信度（`--joint`） | 1.65× |
| 块大小 32→8 | 1.81× |
| **CPU logit 路径优化**（哈希→直索引、exp 截断） | +28% |
| **refresh 只重编本块**（O(block) 而非 O(n)） | +22% |
| **快照放显存**（`ON_DEVICE`，62.8MB 不过 PCIe） | +20% |
| **块大小 8→2**（小块联合歧义小，前向便宜得多） | +59% |
| **out_ids 恒定**（每步都算全部 logits，让 CUDA Graph 可复用） | +14% |
| **禁用 CUDA Graph**（图本就在反复重捕获，禁用更稳） | +10% |

CPU logit / refresh / 快照这三项都是**代码审查**挖出来的——它们不在任何计时里，藏了几小时。
最后一项是**参数扫描没扫到边界**（只测了 8/16/32，没测 2/4）。

### 试过但无效的（别再试）

块大小 1/2/4/8/16/32 · 步数 1~32 · 阈值 0.4~0.95 · 联合置信度 0.15~0.99 ·
专家数 2/4/8 · KV q4/q8/f16 · FA on/off · MMQ/cuBLAS/force · CUDA Graph on/off ·
S2D2 · Qwen3-0.6B 推测解码 · SetCommit 联合提交 · logit 数量

**所有「换实现」的路都走过了，剩下的差距是「每 token 1.05 次前向」这个算法常数。**

完整记录见 [`docs/BD-STAGE4.md`](docs/BD-STAGE4.md)。
