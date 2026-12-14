---
title: ops-transformer 算子精读（07）：MLA 与稀疏注意力——DeepSeek 推理的 KV 压缩与 top-k 选择
date: 2026-12-14 13:30:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, MLA, Sparse Attention, DeepSeek, 推理]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）阅读源码整理。所有代码片段均直接摘自仓库，文件路径相对于仓库根目录。本篇是"一对多"结构：精读 `attention/mla_preprocess`（约 16k 行，只讲主路径），概述 `attention/lightning_indexer`、`attention/sparse_flash_attention` 与 `attention/mla_prolog_v2`。

## 0. 为什么讲这个算子（岗位视角）

第 01 篇讲 RoPE 时说过，ops-transformer 的算子是"一个算子 = 一段模型结构的融合"。`mla_preprocess` 把这句话推到了极致：**它把 DeepSeek 系列模型一层注意力里、除了 attention 本身以外的全部前处理，融合成了一个 kernel**——RMSNorm、INT8 量化、三次矩阵乘（下投影、上投影、吸收矩阵）、两次 RoPE、两次写 KV Cache，全在一个 kernel 里完成，而且 Cube 和 Vector 两种核协同流水。

"熟悉 DeepSeek / MLA"是 NPU 算子岗 JD 里的高频关键词，但 MLA 不是一个算子，而是一组算子。把 JD 里的关键词拆开，对应关系如下：

| 岗位 JD 关键词 | 对应的技术点 | 本文章节 |
|---|---|---|
| 熟悉 MLA / DeepSeek 推理 | 低秩 KV 压缩的数学：q_lora_rank、kv_lora_rank、nope/rope 分离、W^UK 吸收 | §1.2 |
| KV Cache 优化 | 每 token 缓存 576 个元素 vs MHA 的 40960 个；PagedAttention 的 block/slot 写入 | §1.3、§4.3 |
| 量化与 W8A8 矩阵乘 | RmsNormQuant（per-tensor 非对称 INT8）、INT8×INT8→INT32 累加→反量化，descale 为 INT64 | §3.1、§4.3 |
| Cube / Vector 协同 | `ProcessCube()` 与 `ProcessVector()` 两种核通过 `FftsCrossCoreSync` 事件同步 | §4.2 |
| 稀疏注意力（DSA） | `lightning_indexer` 选 top-k 位置 → `sparse_flash_attention` 只算被选中的 KV | §6 |
| 算子变体演进 | `mla_preprocess` → `mla_prolog_v2`（权重拆分）→ `_v3` | §6.3 |

## 1. 算子是什么

### 1.1 基本信息

| 项目 | 内容 |
|---|---|
| 算子名 | `MlaPreprocess`（aclnn 接口 `aclnnMlaPreprocess`） |
| 类别 | 推理场景，Multi-Head Latent Attention 前处理 |
| 芯片 | Atlas A2（`ascend910b`）、A3（`ascend910_93`） |
| 输入 dtype | `input`/`gamma_*`/`beta_*`/`cos`/`sin`/`wuk`：FP16 或 BF16；`wdqkv`/`wuq`：INT8 或 BF16；`descale_*`：INT64（FP16 输入）或 FLOAT（BF16 输入）；`bias_*`：INT32 |
| 输入 shape | `input [tokenNum, hiddenSize]`，`wdqkv [2112, hiddenSize]`，`wuq [headNum×192, 1536]`，`wuk [headNum, 128, 512]`，`cos/sin [tokenNum, 64]` |
| 输出 | `q_out [tokenNum, headNum, 512]`、`q_rope_out [tokenNum, headNum, 64]`、`kv_cache_out`、`kr_cache_out`（后两个与输入 cache 同 shape，原地写入） |
| 关键属性 | `cache_mode`（0~3）、`quant_mode`（0~3，仅 0 已实现）、`epsilon`、`do_rms_norm` |
| 约束 | `tokenNum ∈ [0, 256]`；`hiddenSize ∈ [2048, 10240]` 且为 256 的倍数；`headNum ∈ {16, 32, 64, 128}`；`blockNum = 192`，`blockSize = 128` |

### 1.2 数学定义：MLA 在压缩什么

先把论文记号和算子常量对齐。MLA 引入五个维度：`q_lora_rank`（Q 的低秩维度）、`kv_lora_rank`（KV 的低秩维度）、`qk_nope_head_dim`（Q/K 中不加位置编码的部分）、`qk_rope_head_dim`（加 RoPE 的部分）、`v_head_dim`。DeepSeek-V2/V3 公开配置中这五个值分别是 1536、512、128、64、128，`hiddenSize = 7168`（与 UT 的 `hiddenNum = 7168` 一致）。这些数字在算子里不是属性，而是**硬编码的常量**（`attention/mla_preprocess/op_host/mla_preprocess_tiling.cpp:36-41`）：

```cpp
constexpr uint64_t CONCAT_SIZE = 512;          // kv_lora_rank
constexpr uint64_t HIDDEN_STRATE_ROPE = 192;   // qk_nope_head_dim + qk_rope_head_dim = 128 + 64
constexpr uint64_t HIDDEN_STRATE_MM = 2112;    // q_lora_rank + kv_lora_rank + qk_rope_head_dim = 1536 + 512 + 64
constexpr uint64_t HIDDEN_STRATE_RMS = 1536;   // q_lora_rank
constexpr uint64_t HEADDIM = 64;               // qk_rope_head_dim
```

对第 $t$ 个 token 的隐状态 $h_t \in \mathbb{R}^{7168}$，MLA 的前处理分两路。**KV 路**只缓存一个低秩向量加一小段 RoPE 向量：

$$ c^{KV}_t = W^{DKV} h_t, \quad k^C_t = \mathrm{RmsNorm}(c^{KV}_t; \gamma_2), \quad k^R_t = \mathrm{RoPE}(W^{KR} h_t) $$

$$ \text{KV Cache 每 token} = \underbrace{k^C_t}_{\text{kv\_lora\_rank} = 512} \,\|\, \underbrace{k^R_t}_{\text{qk\_rope\_head\_dim} = 64} \in \mathbb{R}^{576} $$

**Q 路**先下投影到 `q_lora_rank`，再按 head 上投影；nope 部分还要再乘一次 $W^{UK}$：

$$ q^C_t = \mathrm{RmsNorm}(W^{DQ} h_t; \gamma_1), \quad q^N_{t,i} = W^{UK}_i \, (W^{UQ}_i q^C_t), \quad q^R_{t,i} = \mathrm{RoPE}(W^{QR}_i q^C_t), \quad i = 1, \dots, \text{headNum} $$

这里 $W^{UQ}_i q^C_t \in \mathbb{R}^{128}$ 是第 $i$ 个头的 nope 部分，$W^{UK}_i \in \mathbb{R}^{512 \times 128}$ 把它"吸收"到 KV 的低秩空间；$W^{QR}_i q^C_t \in \mathbb{R}^{64}$ 是 RoPE 部分。**nope 和 rope 为什么必须分开？** 因为 RoPE 是逐位置的旋转，$q^R_{t,i}{}^\top k^R_s$ 只依赖相对位置；如果把旋转加到 $c^{KV}$ 上，再乘 $W^{UK}$ 就会破坏这个性质。所以 64 维的 rope 部分必须单独缓存、单独计算。

吸收的好处写在注意力打分里：对 query 位置 $t$ 和 key 位置 $s$，

$$ \langle q_{t,i}, k_s \rangle = {q^N_{t,i}}^\top c^{KV}_s + {q^R_{t,i}}^\top k^R_s = \big(W^{UK}_i q^{UQ}_{t,i}\big)^{\top} c^{KV}_s + {q^R_{t,i}}^\top k^R_s = {q^{UQ}_{t,i}}^\top \big((W^{UK}_i)^{\top} c^{KV}_s\big) + {q^R_{t,i}}^\top k^R_s $$

无论从哪边看，都不需要把 $c^{KV}_s$ 展开成 128 个头的 K，这正是 KV Cache 能压缩的根本原因。算子 README 用更直白的写法给出了同一件事（`attention/mla_preprocess/README.md:38-54`）：$q^N = \mathrm{RmsNormQuant}(x) \cdot W^{DQKV} \cdot W^{UK}$，$q^R = \mathrm{ROPE}(x^Q)$，$k^N = \mathrm{Cache}(\mathrm{RmsNorm}(x))$，$k^R = \mathrm{Cache}(\mathrm{ROPE}(x))$。

### 1.3 贯穿全文的 shape 例子

本篇的例子分两层。**模型层**取 B=1、上下文 `seq_kv = 1024`、`headNum = 128`，用来算 KV Cache 的账；**算子层**受 `tokenNum ≤ 256` 的约束，取 `tokenNum = 256`（1024 个 token 的 prefill 分 4 次调用），`hiddenSize = 7168`，`headNum = 128`，`cacheMode = 1`，`quantMode = 0`，FP16 输入，`wdqkv`/`wuq` 为 INT8 NZ 格式、`wuk` 为 FP16 ND 格式。UT 和 example 用的是 `tokenNum = 8`、`headNum = 32`（`tests/ut/op_host/test_mla_preprocess_tiling.cpp:38-40`），本文把 token 数放大到上限以便看清 Tiling 的切分。

先看 W^DQKV 这一刀切在哪。`wdqkv` 的 shape 是 `[2112, 7168]`，输出 2112 列被拆成三段：

<div style="display:flex;gap:4px;align-items:stretch;margin:8px 0;">
  <span style="background:#e3f2fd;padding:6px 10px;border-radius:4px;flex:576;">W^DKV + W^KR：576 行<br><b>c_kv 512</b>（kv_lora_rank）+ <b>k_rope 64</b>（qk_rope_head_dim）</span>
  <span style="background:#e8f5e9;padding:6px 10px;border-radius:4px;flex:1536;">W^DQ：1536 行<br><b>q_c 1536</b>（q_lora_rank）</span>
</div>

<div style="display:flex;gap:4px;align-items:stretch;margin:8px 0;">
  <span style="background:#fff3e0;padding:6px 10px;border-radius:4px;flex:128;">wuq 输出每头<br><b>128</b> nope（qk_nope_head_dim）</span>
  <span style="background:#fce4ec;padding:6px 10px;border-radius:4px;flex:64;">wuq 输出每头<br><b>64</b> rope（qk_rope_head_dim）</span>
  <span style="background:#f3e5f5;padding:6px 10px;border-radius:4px;flex:512;">wuk：[128, 512] 每头<br>nope 128 → 吸收到 <b>512</b></span>
</div>

**KV Cache 压缩前后对比**（FP16，每 token；MHA 按"128 头、K 维 192 = 128+64、V 维 128"的同等配置计算）：

<table style="border-collapse:collapse;margin:8px 0;">
<tr style="background:#eeeeee;"><th style="padding:6px 10px;border:1px solid #ccc;">方案</th><th style="padding:6px 10px;border:1px solid #ccc;">每 token 缓存元素</th><th style="padding:6px 10px;border:1px solid #ccc;">每 token 字节</th><th style="padding:6px 10px;border:1px solid #ccc;">seq = 1024 总字节</th></tr>
<tr><td style="padding:6px 10px;border:1px solid #ccc;">MHA（128 头）</td><td style="padding:6px 10px;border:1px solid #ccc;background:#ffebee;">128 × (192 + 128) = 40,960</td><td style="padding:6px 10px;border:1px solid #ccc;background:#ffebee;">81,920 B = 80 KiB</td><td style="padding:6px 10px;border:1px solid #ccc;background:#ffebee;">80 MiB</td></tr>
<tr><td style="padding:6px 10px;border:1px solid #ccc;">MLA（本算子 cacheMode 1）</td><td style="padding:6px 10px;border:1px solid #ccc;background:#e8f5e9;">512 + 64 = 576</td><td style="padding:6px 10px;border:1px solid #ccc;background:#e8f5e9;">1,152 B = 1.125 KiB</td><td style="padding:6px 10px;border:1px solid #ccc;background:#e8f5e9;">1.125 MiB</td></tr>
<tr><td style="padding:6px 10px;border:1px solid #ccc;"><b>压缩比</b></td><td colspan="3" style="padding:6px 10px;border:1px solid #ccc;"><b>40,960 / 576 = 71.1×</b>，节省 98.6%</td></tr>
</table>

<div style="border-left:4px solid #43a047;background:#f1f8e9;padding:8px 12px;margin:10px 0;">
<b>关键结论</b>：MLA 把 KV Cache 从"每头一份 K 和 V"变成"所有头共享一份 512 维 c_kv + 一份 64 维 k_rope"，代价是每次注意力要多乘一次 W^UK（吸收）。上面 71× 的比例是同等维度配置下的算术结果，不含量化。
</div>

**算子层各输入输出的字节数**（tokenNum = 256，FP16 = 2 B，INT8 = 1 B）：

| 张量 | shape | 字节 | 备注 |
|---|---|---|---|
| `input` | [256, 7168] FP16 | 3.5 MiB | 每行一个 token |
| `wdqkv` | [2112, 7168] INT8 | 14.44 MiB | 下投影权重 |
| `wuq` | [24576, 1536] INT8 | 36 MiB | 24576 = 128 × 192 |
| `wuk` | [128, 128, 512] FP16 | 16 MiB | 吸收矩阵，每头一个 |
| `descale_0` / `bias_0` | [2112] INT64 / INT32 | 16.5 KiB / 8.25 KiB | 反量化参数 |
| `descale_1` / `bias_1` | [24576] INT64 / INT32 | 192 KiB / 96 KiB | 反量化参数 |
| `gamma_0`/`beta_0` | [7168] FP16 | 14 KiB 各 | 第一次 RMSNorm |
| `gamma_1`/`beta_1` | [1536] FP16 | 3 KiB 各 | 第二次 RMSNorm |
| `gamma_2` | [512] FP16 | 1 KiB | c_kv 的 RMSNorm，无 beta |
| `cos` / `sin` | [256, 64] FP16 | 32 KiB 各 | RoPE 表 |
| `kv_cache` | [192, 128, 1, 576] FP16 | 27 MiB | 192 块 × 128 slot；本次只写 256 个 slot = 256 KiB |
| `kv_cache_rope` | [192, 128, 1, 64] FP16 | 3 MiB | 本次写 256 × 64 × 2 = 32 KiB |
| `slot_mapping` | [256] INT32 | 1 KiB | 每个 token 写到哪个 slot |
| `q_out` | [256, 128, 512] FP16 | 32 MiB | 吸收后的 Q nope |
| `q_rope_out` | [256, 128, 64] FP16 | 4 MiB | Q rope |

> 注：README 写 cacheMode 1 时 `kvCache` 为 `[blockNum, blockSize, 1, 512]`，而 UT/example/kernel UT 传入的是 `[192, 128, 1, 576]`；kernel 侧只按 `slot × 512` 和 `slot × 64` 计算偏移（§4.3），本文按 UT 的 shape 记，这一点标记为**待确认**。

## 2. 工程结构

### 2.1 目录结构

```text
attention/mla_preprocess/
├── op_host/
│   ├── mla_preprocess_def.cpp            # 算子定义：24 个输入、4 个输出、13 个属性，按 SoC 注册
│   ├── mla_preprocess_infershape.cpp     # 输出 shape 随 cacheMode 推导
│   ├── mla_preprocess_tiling.h/.cpp      # Tiling 入口：三个 matmul 的切分 + RMSNorm/RoPE/EinSum 的切分
│   └── mla_preprocess_tilingdata.h       # MlaTilingData：Host 与 Device 的契约（含 mm1/mm2/mm3 子结构）
├── op_kernel/
│   ├── mla_preprocess.cpp                # kernel 入口：按 tiling key 分发到 MLAOperation<cacheMode, F1, F2, F3>
│   ├── mla_preprocess_fp16.h             # FP16 主路径（2656 行）：MLAOperation、PpMatmulW8a8、RopeFp16、RmsNormQuant…
│   ├── mla_preprocess_bf16.h             # BF16 路径（3093 行）
│   ├── mla_preprocess_no_quant.h         # BF16 权重不量化的路径
│   ├── gm_to_l1_iterator.h / l1_to_l0_iterator.h / l0c_to_gm_iterator.h …  # Cube 侧 GM→L1→L0A/B→L0C→GM 的搬运迭代器
│   └── mla_mma.h / mla_simd.h / mla_mem.h / mla_kernel_utils.h            # Mmad 封装、向量工具、内存布局
├── examples/test_aclnn_mla_preprocess.cpp
├── tests/ut/op_host/test_mla_preprocess_{tiling,infershape}.cpp
└── tests/ut/op_kernel/test_mla_preprocess.cpp   # ICPU_SET_TILING_KEY(56) 跑 kernel
```

### 2.2 调用链路

```mermaid
flowchart TD
    A["用户代码 examples/test_aclnn_mla_preprocess.cpp"] --> B["aclnnMlaPreprocessGetWorkspaceSize(...)"]
    B --> C["op_host: InferShapeMlaPreprocess 按 cacheMode 推 q_out / q_rope_out"]
    C --> D["op_host: TilingMLAPreprocess"]
    D --> D1["RmsNormQuantTiling: 按向量核均分 token 行"]
    D --> D2["RopeConcatTiling: 按 head 行均分到 2 倍 Cube 核数"]
    D --> D3["PpMatmulTilingApi x3: mm1 / mm2 / mm3 的 m0 n0 k0 与 swizzle"]
    D --> D4["SetMlapoWorkSpace: 三段 workspace 取最大值 x3"]
    D --> D5["SetTilingKey: dtype cacheMode 格式 quantMode 位编码"]
    D5 --> E["框架: SetBlockDim(aicNum) 启动 24 个 block"]
    E --> F["op_kernel: mla_preprocess 入口 GET_TILING_DATA"]
    F --> G{"TILING_KEY_IS(56)"}
    G --> H["MLAOperation 模板: cacheMode 1, wdqkv NZ, wuq NZ, wuk ND"]
    H --> I["op.Init(...): 绑定 GM 地址、初始化三个 matmul 与四个向量阶段"]
    I --> J["op.ProcessCube(): Cube 核跑 mm1 mm2 mm3"]
    I --> K["op.ProcessVector(): Vector 核跑 RMSNorm RoPE 写 cache"]
```

和 RoPE 不同的是最后两步：**同一个 kernel 入口被两种核执行**。`ProcessCube()` 的代码包在 `#ifdef __DAV_C220_CUBE__` 里，`ProcessVector()` 包在 `#ifdef __DAV_C220_VEC__` 里，各自只在自己那种核上编译执行。

### 2.3 Host 与 Device 的契约：TilingData + TilingKey

`MlaTilingData`（`op_host/mla_preprocess_tilingdata.h`）可以按语义分成六组：

| 分组 | 字段 | 含义 |
|---|---|---|
| 全局 | `numCore`、`n`（tokenNum）、`hiddtenState`、`epsilon`、`doRmsNorm`、`qDownOutFlag` | 问题规模 |
| 三个 matmul | `mm1` / `mm2` / `mm3`，每个是 `MlaPpMatmulTilingData`：`numBatch, m, k, n, m0, k0, n0, mLoop, kLoop, nLoop, coreLoop, swizzleCount, swizzleDirect, enShuffleK, blockDim, enLoadAllAmat, b0matPingPongBufferLen` | Cube 侧切分 |
| RMSNorm ×2 | `rmsNumCore1/2`、`rmsNumCol1/2`、`rmsNumRow1/2`、`rmsQuantMin1/2` | Vector 侧按行均分 |
| RoPE + Cache | `hiddenSizeQ`、`headNumQ`、`headDim`、`concatSize`、`rotaryCoeff`、`ntokens`、`realCore`、`nlCoreRun`、`lCoreRun`、`maxNPerLoopForUb`、`preCoreLoopTime`、`preCoreLoopNLast`、`lastCoreLoopTime`、`lastCoreLoopNLast` | 按 head 行均分 |
| EinSumQuant | `esqFrontCore` … `esqColTail`（11 个） | 仅 cacheMode 2 的 per-head INT8 量化 |
| workspace | `maxWorkspaceSize` | Device 侧据此切出 s1/s2/s3 |

三个 matmul 共用同一个子结构体，Host 用 `set_xxx()` 写、Device 用 `get_xxx()` 读：

```cpp
// attention/mla_preprocess/op_host/mla_preprocess_tilingdata.h:25-44
BEGIN_TILING_DATA_DEF(MlaPpMatmulTilingData)
TILING_DATA_FIELD_DEF(int64_t, numBatch);
TILING_DATA_FIELD_DEF(int64_t, m);
TILING_DATA_FIELD_DEF(int64_t, k);
TILING_DATA_FIELD_DEF(int64_t, n);
TILING_DATA_FIELD_DEF(int64_t, m0);
TILING_DATA_FIELD_DEF(int64_t, k0);
TILING_DATA_FIELD_DEF(int64_t, n0);
TILING_DATA_FIELD_DEF(int64_t, mLoop);
TILING_DATA_FIELD_DEF(int64_t, kLoop);
TILING_DATA_FIELD_DEF(int64_t, nLoop);
TILING_DATA_FIELD_DEF(int64_t, coreLoop);
TILING_DATA_FIELD_DEF(int64_t, swizzleCount);
TILING_DATA_FIELD_DEF(int64_t, swizzleDirect);
TILING_DATA_FIELD_DEF(int64_t, enShuffleK);
TILING_DATA_FIELD_DEF(int64_t, blockDim);
TILING_DATA_FIELD_DEF(int64_t, enLoadAllAmat);
TILING_DATA_FIELD_DEF(int64_t, b0matPingPongBufferLen);
END_TILING_DATA_DEF;
```

`MlaTilingData` 里再以 `TILING_DATA_FIELD_DEF_STRUCT(MlaPpMatmulTilingData, mm1)` 的方式嵌入三份（`mm1`/`mm2`/`mm3`），所以 §3.3 表里每个数字都能在 Device 侧通过 `mlaParams.mm1.get_m0()` 这样的访问器拿到。

**Tiling key 的编码规则**（`mla_preprocess_tiling.cpp:459-468`）是一个 8 位的位域，再加一个"不量化"的偏移：

```cpp
uint64_t tilingKey = static_cast<uint64_t>(inDtype == ge::DT_BF16);          // bit7: BF16
tilingKey = (tilingKey << 2) + static_cast<uint64_t>(param.cacheMode);      // bit6-5: cacheMode
tilingKey = (tilingKey << 1) + static_cast<uint64_t>(formatWeight1 == ge::FORMAT_FRACTAL_NZ); // bit4: wdqkv NZ
tilingKey = (tilingKey << 1) + static_cast<uint64_t>(formatWeight2 == ge::FORMAT_FRACTAL_NZ); // bit3: wuq NZ
tilingKey = (tilingKey << 1) + static_cast<uint64_t>(formatWeight3 == ge::FORMAT_FRACTAL_NZ); // bit2: wuk NZ
tilingKey = (tilingKey << 2) + static_cast<uint64_t>(param.quantMode);      // bit1-0: quantMode
if (!doRmsQuant) { tilingKey += 1000; }  // 1000 : 代表匹配量化输入分支
```

于是本文例子 `FP16 / cacheMode 1 / wdqkv NZ / wuq NZ / wuk ND / quantMode 0` 的 key 是 $0 \times 2^7 + 1 \times 2^5 + 1 \times 2^4 + 1 \times 2^3 + 0 \times 2^2 + 0 = 32 + 16 + 8 = 56$，与 UT 断言的 `expectTilingKey = 56UL` 一致。kernel 入口文件里的注释直接写出了这个含义：`TILING_KEY_IS(56)` 对应 `fp16_cm1_nz_nz_nd_qm0`。

## 3. Host 侧：Tiling 设计

### 3.1 算子定义（`mla_preprocess_def.cpp` 节选）

```cpp
this->Input("input").ParamType(REQUIRED).DataType(qDtype).Format(qFormat).AutoContiguous();
this->Input("quant_offset_0").ParamType(REQUIRED).DataType(int8_Dtype).Format(qFormat).AutoContiguous();
this->Input("wdqkv").ParamType(REQUIRED).DataType(int8_fp16_Dtype).Format(nzFormat).AutoContiguous();
this->Input("descale_0").ParamType(REQUIRED).DataType(int64_fp32_Dtype).Format(qFormat).AutoContiguous();
this->Input("wuk").ParamType(REQUIRED).DataType(qDtype).Format(nd_nd_nz_Format).AutoContiguous();
this->Input("kv_cache").ParamType(REQUIRED).DataType(fp16_int8_Dtype).Format(nd_nz_Format).AutoContiguous();
// ... 共 24 个输入、4 个输出 ...
this->Attr("wdq_dim").AttrType(OPTIONAL).Int(HUNDRED_TWENTY_EIGHT);   // 默认 128
this->Attr("q_rope_dim").AttrType(OPTIONAL).Int(SIXTY_FOUR);
this->Attr("k_rope_dim").AttrType(OPTIONAL).Int(SIXTY_FOUR);
this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-05f);
this->Attr("cache_mode").AttrType(OPTIONAL).Int(0);
this->Attr("quant_mode").AttrType(OPTIONAL).Int(0);
// ...
this->AICore().AddConfig("ascend910b", aicore_config);
this->AICore().AddConfig("ascend910_93", aicore_config);
```

三处值得注意：**dtype 用向量枚举**——`qDtype` 是 24 个元素的列表，每个位置对应一个输入的允许类型，`int8_fp16_Dtype` 前 12 项是 INT8、后 12 项是 FP16/BF16，意思是"同一个输入 slot 允许 INT8 或浮点"；**`descale_*` 的 dtype 跟着 `input` 走**——FP16 输入用 INT64 descale，BF16 输入用 FLOAT（`int64_fp32_Dtype`），对应两种不同的反量化实现；**`wdq_dim` 的默认值是 128**，而 README 写"目前只支持 1536"，两者不一致，以 README 为准并标记**待确认**。

### 3.2 Tiling 划分表：什么输入走哪条路径

这个算子没有用第 01 篇的 `REGISTER_OPS_TILING_TEMPLATE` 注册表，而是**一个 tiling 函数 + 位编码 key**。所有路径都在同一份 host 代码里，由 key 在 device 侧分发：

| cacheMode | 含义（`mla_preprocess_fp16.h:59-62`） | kv_cache_out（README） | q_out | key（FP16，wdqkv/wuq 为 NZ、wuk 为 ND） |
|---|---|---|---|---|
| 0 | `CACHE_MODE_KVCACHE`：单入单出，k 与 rope 拼接 | [blockNum, blockSize, 1, 576] | [tokenNum, headNum, 576]（nope 512 + rope 64 拼在一起） | 24 |
| 1 | `CACHE_MODE_KROPE_CTKV`：双入双出 | [blockNum, blockSize, 1, 512] + kr [., ., 1, 64] | [tokenNum, headNum, 512] + q_rope_out [., ., 64] | 56 |
| 2 | `CACHE_MODE_INT8_NZCACHE`：高性能 cache，NZ 存储，ctkv 为 INT8 | [blockNum, headNum×512/32, blockSize, 32] INT8 | [tokenNum, headNum, 512] INT8 | 88 |
| 3 | `CACHE_MODE_NZCACHE`：NZ 存储，不做 INT8 | [blockNum, headNum×512/16, blockSize, 16] | [tokenNum, headNum, 512] | 120 |

三个权重全是 NZ 时 key 分别再加 28（28 / 60 / 92 / 124）；三个全是 ND 时为 0 / 32 / 64 / 96（kernel 入口里 `TILING_KEY_IS(64)` 对应 `CACHE_MODE_INT8_NZCACHE, ND, ND, ND`，可以对照）。key 的低两位再区分 `quantMode`（+1 是 per-token 对称量化，走 `MLAOperation<half, 1, …, QuantMode::PER_TOKEN_SYMM_QUANT>` 这另一套模板），+1000 是 BF16 权重不量化（走 `mla_preprocess_no_quant.h`）。整个入口文件 1206 行，几乎全是这样一棵 if 树，共 100 多个 key。

### 3.3 用 §1.3 的 shape 算一遍 tiling

host 侧 `Init()`（`mla_preprocess_tiling.cpp:647-661`）依次调用四个切分函数。平台取 Atlas A2 的 24 个 Cube 核（`aicNum`）、48 个向量核（`aivNum`）。

**(a) 三个 matmul 的切分。** 三个 `PpMatmulTilingApi` 的构造参数是：

```cpp
// numBatch, m, k, n, transA, transB, enDequant
PpMatmulTilingApi mm1TilingApi(1, param.N, hiddtenState, HIDDEN_STRATE_MM, false, true, enDequant, deqOnTheFly, aicNum, ...);   // x_q · W^DQKV
PpMatmulTilingApi mm2TilingApi(1, param.N, HIDDEN_STRATE_RMS, param.headNum * HIDDEN_STRATE_ROPE, false, true, enDequant, ...); // q_c · W^UQ
PpMatmulTilingApi mm3TilingApi(param.headNum, param.N, CONST_128, CONCAT_SIZE, false, false, false, deqOnTheFly, aicNum, ...);  // q_nope · W^UK，按 head 分 batch
```

`GetTileSize()` 的逻辑是：在 16×16 到 512×512 的 (m0, n0) 候选里，剔除 L0C 放不下的（`m0 × n0 × 4 B > 128 KiB`）和反量化路径下 `n0 > 256` 的，用代价函数 $1/n_0 + 1/m_0$（A、B 都在 L2 里时系数为 1）挑最小者；随后 `UpdateTileSize()` 对"M 一轮就能算完、B 需要转置"的情况做一次特判，把 n0 改成"让每个核至少分到一块"的宽度；最后 `Swizzle()` 在 1~blockDim 里找一个 swizzle 宽度，让相邻核读的 B 块尽量重叠。按源码逐步算：

| | mm1：x_q · W^DQKV | mm2：q_c · W^UQ | mm3：q_nope · W^UK |
|---|---|---|---|
| batch × M × K × N | 1 × 256 × 7168 × 2112 | 1 × 256 × 1536 × 24576 | 128 × 256 × 128 × 512 |
| 代价函数选中 | m0 = 256, n0 = 128 | m0 = 256, n0 = 128 | m0 = 128, n0 = 256 |
| `UpdateTileSize` 特判 | n0 = 96（2112 / 24 核 ≈ 88，向上取 16 的倍数） | 保持 128 | 不触发（transB = false） |
| 最终 m0 × n0 | 256 × 96 → L0C 96 KiB | 256 × 128 → L0C 128 KiB（满） | 128 × 256 → L0C 128 KiB（满） |
| mLoop / nLoop / kLoop | 1 / 22 / 14 | 1 / 192 / 3 | 2 / 2 / 1 |
| coreLoop → blockDim | 22 → 22 核 | 192 → 24 核（每核 8 块） | 512 → 24 核（每核约 21 块） |
| k0 | 512 | 512 | 256（K 只有 128，一轮算完） |
| swizzle | count = 8, direct = 1 (Nz) | count = 8, direct = 1 | count = 3, direct = 1 |

k0 的来历：反量化路径下 L1 可用 $524288 - 2048 - 4096 = 518144$ B，减半做 ping-pong 后每个 k 步放 A 和 B 各一份：$k_0 = \lfloor (518144 / 2) / ((256 + 96) \times 1\,\text{B}) \rfloor = 736$，再向下取 512 的倍数得 512。于是 mm1 每个 k 步搬 A = 256 × 512 = 128 KiB、B = 96 × 512 = 48 KiB，共 176 KiB，14 步覆盖 K = 7168。

**(b) RMSNorm 的切分**（`RmsNormQuantTiling`）：按向量核均分 token 行，`row_work = ⌈256 / 48⌉ = 6`，实际需要 $\lceil 256/6 \rceil = 43$ 个向量核：42 个核各 6 行，最后 1 个核 4 行。

**(c) RoPE 的切分**（`RopeConcatTiling`）：把"token × head"看成行，`allHeadNum = 256 × 128 = 32768` 行，`maxCore = 24 × 2 = 48`，每核 $\lceil 32768 / 48 \rceil = 683$ 行。UB 每行要放 q（FP16 + FP32）、反向 q（FP32）、sin/cos（FP16 + FP32）和拼接缓冲，`allSize = 64 × (3 × 6 + 2 × 4) + 512 × 2 = 2688` B，`maxNPerLoopForUb = ⌊196352 / 2688⌋ = 73` 行，所以每核循环 $\lceil 683 / 73 \rceil = 10$ 次。

```mermaid
flowchart LR
    subgraph SG1["mm1: M=256 K=7168 N=2112"]
        A1["m0=256 行: 全部 token 一块"] --> A2["n0=96 列 x 22 块"]
        A2 --> A3["22 个 Cube 核各 1 块"]
        A3 --> A4["每块沿 K 走 14 步, 每步 512"]
    end
    subgraph SG2["mm2: M=256 K=1536 N=24576"]
        B1["m0=256 行"] --> B2["n0=128 列 x 192 块"]
        B2 --> B3["24 个 Cube 核各 8 块"]
        B3 --> B4["每块沿 K 走 3 步"]
    end
    subgraph SG3["RMSNorm: 256 行按 48 向量核均分"]
        C1["row_work = 6 行/核"] --> C2["43 核有活: 42 核 x 6 行 + 1 核 x 4 行"]
    end
    subgraph SG4["RoPE: 256 x 128 = 32768 个 head 行"]
        D1["48 核各 683 行"] --> D2["UB 每次 73 行, 循环 10 次"]
    end
```

### 3.4 workspace 大小

`SetMlapoWorkSpace()` 把中间结果放在用户 workspace 里，分四项取最大（`mla_preprocess_tiling.cpp:477-493`）：

| 项 | 公式 | 本文例子 | 内容 |
|---|---|---|---|
| S1 | `n × hiddenSize × 1 B`（cacheMode 2 时取与 `headNum × 512 × 2 B` 的较大者） | 256 × 7168 = 1.75 MiB | 量化后的 $x_q$，INT8 |
| S2 | `n × headNum × 192 × 2 B` | 256 × 24576 × 2 = 12 MiB | mm2 输出，每头 192 列 |
| S3 | `n × 2112 × 2 B` | 256 × 2112 × 2 = 1.03 MiB | mm1 输出 |
| S4 | `n × max(headNum × 192, 2112) × 8 B` | 256 × 24576 × 8 = 48 MiB | INT64 中间量 |

`maxWorkspaceSize = 48 MiB`；FP16 路径申请 `3 × 48 MiB = 144 MiB` 加系统 workspace（BF16 或 per-token 量化路径是 `4 ×` 再加 `n × 8 B`）。Device 侧按 `maxWorkspaceSize` 把它切成 `s1Gm / s2Gm / s3Gm` 三段。注意实际只用到了 S1~S3 的量级，S4 这一项在 FP16 路径下是按 INT64 预留的，这一点是读代码得到的事实，其设计意图标记**待确认**。

## 4. Device 侧：Kernel 设计

### 4.1 kernel 入口与按 key 分发

```cpp
// attention/mla_preprocess/op_kernel/mla_preprocess.cpp:26-53
extern "C" __global__ __aicore__ void
mla_preprocess(GM_ADDR hiddenStateGm, GM_ADDR gamma1Gm, /* ...24 个输入... */ GM_ADDR qGm,
               GM_ADDR keycacheOutGm, GM_ADDR qGm2, GM_ADDR keycacheOutGm2, GM_ADDR workspace, GM_ADDR tiling)
{
    SetAtomicnone();
    SetMasknorm();
    GET_TILING_DATA(tilingData, tiling);
    auto s1Gm = AscendC::GetUserWorkspace(workspace);
    auto s2Gm = s1Gm + tilingData.maxWorkspaceSize;
    auto s3Gm = s2Gm + tilingData.maxWorkspaceSize;
#if ORIG_DTYPE_INPUT == DT_FLOAT16
    if (TILING_KEY_IS(0)) {
        MLAOperation<CACHE_MODE_KVCACHE, DataFormat::ND, DataFormat::ND, DataFormat::ND> op(tilingData);
        op.Init(hiddenStateGm, /* ... */ s1Gm, s2Gm, s3Gm, nullptr);
        op.ProcessCube();
        op.ProcessVector();
    } else if (TILING_KEY_IS(4)) { /* ... */
    // ...
    } else if (TILING_KEY_IS(56)) {
        MLAOperation<CACHE_MODE_KROPE_CTKV, DataFormat::NZ, DataFormat::NZ, DataFormat::ND> op(tilingData);
        op.Init(hiddenStateGm, /* ... */ s1Gm, s2Gm, s3Gm, nullptr);
        op.ProcessCube();
        op.ProcessVector();
    }
```

三个细节：**`ORIG_DTYPE_INPUT` 是编译期宏**，FP16 和 BF16 分别包含不同的头文件、各自编译；**模板参数是 `cacheMode + 三个权重的格式`**，正是 tiling key 的全部信息，所以 key 和模板实例一一对应；**每个 block 都调用了 `ProcessCube()` 和 `ProcessVector()`**，由宏把各自不相关的半边裁掉，这就是 Cube/Vector 协同的入口形态。

### 4.2 数据流

`Init()` 把所有 GM 地址绑到 `GlobalTensor` 上，并顺手把三个 matmul 和四个向量阶段"接线"（`mla_preprocess_fp16.h:2177-2254`）。把它的参数对照着读，整条流水线就出来了：

```mermaid
flowchart LR
    H["GM hiddenState [256,7168] FP16"] --> V1
    subgraph VEC["Vector 核 (48 个)"]
        V1["rmsNormQuant1: RMSNorm gamma_0 + INT8 量化"]
        V2["rmsNormQuant2: 对 s3 的 576..2112 列做 RMSNorm gamma_1 + 量化"]
        V3["RmsNormAndRopeConvergence1: s3 前 576 列 RMSNorm gamma_2 + RoPE + 按 slot 写 cache"]
        V4["ropeFp16: s2 每头 128..192 列 RoPE 写 q_rope_out"]
    end
    subgraph CUBE["Cube 核 (22-24 个)"]
        M1["mm_w8a8_1: s1 x wdqkv"]
        M2["mm_w8a8_2: s1 x wuq"]
        M3["mm_ein_sum: s2 x wuk"]
    end
    S1["workspace s1: INT8 [256,7168] 后复用为 [256,1536]"]
    S3["workspace s3: FP16 [256,2112]"]
    S1Q["workspace s1 第二次: INT8 [256,1536]"]
    S2["workspace s2: FP16 [256,24576]"]
    Q["q_out [256,128,512]"] 
    QR["q_rope_out [256,128,64]"]
    KC["kv_cache_out 按 slot 写 512"] 
    KR["kr_cache_out 按 slot 写 64"]
    V1 --> S1 --> M1 --> S3
    S3 --> V2 --> S1Q --> M2 --> S2
    S2 --> M3 --> Q
    S2 --> V4 --> QR
    S3 --> V3 --> KC
    V3 --> KR
```

注意 **s1 被用了两次**：第一次是 `rmsNormQuant1` 的输出（INT8 的 $x_q$，7168 列），第二次是 `rmsNormQuant2` 的输出（INT8 的 $q_c$，1536 列）。两次之间隔着 mm1 读 s1，所以 host 只需按最大的 7168 列申请。s3 的 2112 列在 Vector 侧被两段代码分别消费：`RmsNormAndRopeConvergence1` 从行首拷 576 列，`rmsNormQuant2` 跳过前 576 列（`SPLIT_SIZE_ONE` 作为输入列偏移传入）处理后面 1536 列。

### 4.3 核心计算步骤

**① INT8 反量化矩阵乘的接线。** `PpMatmulW8a8` 的模板参数是 `transA, transB, withBias, swizzleDir, formatA, formatB`，内部类型固定为 INT8 输入、INT32 累加、INT32 bias、INT64 descale、FP16 输出：

```cpp
// attention/mla_preprocess/op_kernel/mla_preprocess_fp16.h:1483-1497
template <bool transA, bool transB, bool withBias, uint32_t swizzleDir, DataFormat formatA = DataFormat::ND,
          DataFormat formatB = DataFormat::NZ>
class PpMatmulW8a8 {
    using InDtype = int8_t;
    using OutDtype = half;
    using AccumDtype = int32_t;
    using BiasDtype = int32_t;
    using ScaleDtype = uint64_t;
    using CopyGmToCbuf = gm_to_l1<ArchType::ASCEND_V220, InDtype, srcFormat, dstFormat>;
    using LoadCbufToCa = l1_to_l0_a<ArchType::ASCEND_V220, InDtype, transA, DataFormat::ZN, DataFormat::ZZ>;
    using LoadCbufToCb = l1_to_l0_b<ArchType::ASCEND_V220, InDtype, transB, DataFormat::ZN, DataFormat::NZ>;
    using Mmad = mmad<ArchType::ASCEND_V220, InDtype, InDtype, AccumDtype, false>;
    using CopyCcToGm = l0c_to_gm<ArchType::ASCEND_V220, DataFormat::ND, OutDtype, AccumDtype>;
```

`Init()` 里三次调用的顺序是 mm1 → mm2 → mm3，A/B/C 的绑定如下：

```cpp
// attention/mla_preprocess/op_kernel/mla_preprocess_fp16.h:2177-2216（节选）
mm_w8a8_1.Init(s1GmTensor, wdqkvGmTensor, bias1gmTensor, descale1gmTensor, s3GmTensor, mlaParams, 0);
mm_w8a8_1.PreloadDoubleWeight();
// ...
mm_w8a8_2.Init(s1GmTensor, wuqGmTensor, bias2gmTensor, descale2gmTensor, s2GmTensor, mlaParams, 1);
if constexpr (cacheMode == CACHE_MODE_INT8_NZCACHE) {
    mm_ein_sum.Init(s2Gm, wukGm, s1Gm, mlaParams);   // cacheMode 2 先写回 s1 再做 per-head 量化
} else {
    mm_ein_sum.Init(s2Gm, wukGm, qGm, mlaParams);    // 其他模式直接写 q_out
}
```

**② K 通路：RMSNorm + RoPE + 写 cache。** `RmsNormAndRopeConvergence1` 是 MLA"ReshapeAndCache"的真实样子。它逐 token 读 `slot_mapping`，-1 就跳过；从 s3 行首拷 576 个 FP16，前 512 做 RMSNorm（注意只有 gamma，没有 beta），后 64 做 RoPE，再按 slot 算偏移写入两块 cache：

```cpp
// attention/mla_preprocess/op_kernel/mla_preprocess_fp16.h:2291-2331（节选）
for (uint64_t loop = 0; loop < sN; ++loop) {
    uint64_t offset = vectorBlockIdx * static_cast<uint64_t>(row_work) * num_col_2 + loop * MM1_OUT_SIZE;
    int64_t slotValue = static_cast<int64_t>(slotMappingTensor.GetValue(loop));
    if (slotValue == -1) { continue; }
    AscendC::DataCopy(srcTensor, s3GmTensor[offset], SPLIT_SIZE_ONE);          // 576 = 512 + 64
    AscendC::DataCopy(sinTensor, sin1GmTensor[(row_work * vectorBlockIdx + loop) * SPLIT_RMSNRORM_SIZE_TWO], SPLIT_RMSNRORM_SIZE_TWO);
    AscendC::DataCopy(cosTensor, cos1GmTensor[(row_work * vectorBlockIdx + loop) * SPLIT_RMSNRORM_SIZE_TWO], SPLIT_RMSNRORM_SIZE_TWO);
    uint64_t cacheStart1 = static_cast<uint64_t>(slotValue) * static_cast<uint64_t>(SPLIT_RMSNRORM_SIZE_ONE);  // slot * 512
    uint64_t cacheStart2 = static_cast<uint64_t>(slotValue) * static_cast<uint64_t>(SPLIT_RMSNRORM_SIZE_TWO);  // slot * 64
    /* RmsNorm start */
    Cast(rmsNormTensor, srcTensor, AscendC::RoundMode::CAST_NONE, SPLIT_RMSNRORM_SIZE_ONE);
    Mul(calTensor, rmsNormTensor, rmsNormTensor, SPLIT_RMSNRORM_SIZE_ONE);
    ReduceSumCustom(calTensor[SPLIT_RMSNRORM_SIZE_ONE], calTensor, calTensor[SPLIT_RMSNRORM_SIZE_ONE * 2], SPLIT_RMSNRORM_SIZE_ONE);
    float rms = sqrt(calTensor.GetValue(SPLIT_RMSNRORM_SIZE_ONE) / SPLIT_RMSNRORM_SIZE_ONE + epsilon_);
    Duplicate(calTensor, rms, SPLIT_RMSNRORM_SIZE_ONE);
    Div(calTensor, rmsNormTensor, calTensor, SPLIT_RMSNRORM_SIZE_ONE);
    Mul(rmsNormTensor, gammaFp32, calTensor, SPLIT_RMSNRORM_SIZE_ONE);         // 只乘 gamma_2
    /* RmsNorm end */
```

RoPE 部分紧接着用 `revertOffset = 64 / 2 = 32` 做前后半交换、`Duplicate(-1 / +1)` 做符号翻转，再乘 cos/sin 相加——和第 01 篇的 half 模式是同一套变换，只是作用在 64 维而不是 128 维上。写回时 `cacheMode 1` 走最后那个 `else` 分支：`DataCopy(keycacheGmTensor1[cacheStart1], outTmpTensor, 512)` 和 `DataCopy(keycacheGmTensor2[cacheStart2], outTmpTensor[512], 64)`。

**③ Q 通路：每头 192 列里的后 64 列做 RoPE。** `RopeFp16::Process()` 的 `qOffset = startHead * 192 + 128` 说明 mm2 的输出每头是 192 列：前 128 列是 nope（留给 mm3 去乘 wuk），后 64 列是 rope。它用 `ExpandNeg` 预先构造一个 $[-1, \dots, -1, +1, \dots, +1]$ 掩码，把"交换 + 取负"合并成一次 `Mul`：

```cpp
// attention/mla_preprocess/op_kernel/mla_preprocess_fp16.h:356-379（节选）
uint32_t repeatTime = this->headDim * loopN;
AscendC::Mul(inputQCastFP32, inputCosCastFP32, inputQCastFP32, repeatTime);   // q * cos
AscendC::Mul(reverseQ, negLocal, reverseQ, repeatTime);                       // swap(q) * [-1, +1]
AscendC::Mul(reverseQ, inputSinCastFP32, reverseQ, repeatTime);               // ... * sin
AscendC::Add(inputQCastFP32, reverseQ, inputQCastFP32, repeatTime);           // + q * cos
AscendC::Cast(inputQ, inputQCastFP32, AscendC::RoundMode::CAST_RINT, loopN * this->headDim);
if constexpr (CacheMode == CACHE_MODE_KVCACHE) {
    AscendC::DataCopy(this->outRopeConcatGm_[outQOffset], inputQ, {loopN, headBlockLen, 0, concatBlockLen});
} else {
    AscendC::DataCopy(this->outRopeConcatGm2_[outQOffset2], inputQ, loopN * this->headDim);  // cacheMode 1: 单独写 q_rope_out
}
```

**④ Cube 侧的主循环与跨核同步。** `ProcessCube()` 只有十几行，但把三个 matmul 和四个同步点串成了一条流水线；每个 `FftsCrossCoreSync` / `WaitFlagDev` 的事件 ID 就是 §4.2 图里的那条边：

```cpp
// attention/mla_preprocess/op_kernel/mla_preprocess_fp16.h:2508-2528
template <int8_t cacheMode, DataFormat weightFormat1, DataFormat weightFormat2, DataFormat weightFormat3>
__aicore__ inline void MLAOperation<cacheMode, weightFormat1, weightFormat2, weightFormat3>::ProcessCube()
{
#ifdef __DAV_C220_CUBE__
    mm_w8a8_1.Process();
    FftsCrossCoreSync<PIPE_FIX, 0>(RMSNORMQUANT2);
    WaitFlagDev(RMSNORMQUANT2);
    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(MM1QUANT);

    mm_w8a8_2.PreloadDoubleWeight();
    mm_w8a8_2.Process();
    FftsCrossCoreSync<PIPE_FIX, 0>(MM2OUT);
    mm_ein_sum.PreloadB();
    mm_ein_sum.Process();
    if constexpr (cacheMode == CACHE_MODE_INT8_NZCACHE) {
        FftsCrossCoreSync<PIPE_FIX, 0>(EINSUMOUT);
        WaitFlagDev(EINSUMOUT);
        FftsCrossCoreSync<PIPE_FIX, 0x2>(EINSUMQUANT);
    }
#endif
}
```

读法：Cube 跑完 mm1 后先"发后等"——`CrossCoreSetFlag(MM1QUANT)` 通知 Vector 可以读 s3，`WaitFlagDev(RMSNORMQUANT2)` 等 Vector 把 s1 覆盖成量化后的 $q_c$；然后才能启动 mm2。mm2 结束发 `MM2OUT`，紧接 mm3，不需要再等 Vector。cacheMode 2 多两步：mm3 先写回 s1，等 Vector 做完 per-head 量化（`EINSUMQUANT`）再结束。`PreloadDoubleWeight()` 对应 tiling 里的 `b0matPingPongBufferLen`，在 mm1 计算期间就把 mm2 的 B 矩阵预取到 L1 的 ping-pong 缓冲，让两次 matmul 之间的 L1 搬运空隙尽量短。

### 4.4 用 §1.3 的 shape 走一遍单个核的执行

以 block 0 为例，它同时拥有一个 Cube 核和一个向量核（`vectorBlockIdx = (blockIdx / 2) * 2 + GetSubBlockidx()`）：

| 阶段 | 执行者 | 本核的数据量 | 同步点 |
|---|---|---|---|
| rmsNormQuant1 | Vector | 6 行 × 7168 列：读 6 × 14336 B = 84 KiB FP16，写 6 × 7168 = 42 KiB INT8 | 完成后 `FftsCrossCoreSync(RMSNORMQUANT1)` + `CrossCoreSetFlag<0x2>(MM1)` |
| mm1 | Cube（前 22 个 block） | 1 块 256 × 96：沿 K 走 14 步，每步读 A 128 KiB + B 48 KiB；写 256 × 96 × 2 = 48 KiB FP16 到 s3 | 等 `WaitFlagDev(MM1QUANT)` 后 Cube 继续 |
| rmsNormQuant2 | Vector | 6 行 × 1536 列：读 18 KiB FP16，写 9 KiB INT8 到 s1 | `CrossCoreSetFlag<0x2>(MM2QUANT)` |
| mm2 | Cube | 8 块 256 × 128：每块 K 走 3 步，写 8 × 64 KiB = 512 KiB 到 s2 | `FftsCrossCoreSync(MM2OUT)` |
| K 通路 RMSNorm + RoPE | Vector | 6 个 token：各读 1152 B + cos/sin 256 B，写 1024 B + 128 B | 与 mm3 用 `BMM3SPLIT` 同步 |
| Q 通路 RoPE | Vector | 683 个 head 行分 10 次循环，每次 73 行 × 64 列 | 等 `WaitFlagDev(BMM3SPLIT)` |
| mm3 | Cube | 约 21 块 128 × 256，K = 128 一轮算完；写 21 × 64 KiB 到 q_out | — |

一个 block 全程向 GM 写出的有效数据约 48 KiB（s3）+ 512 KiB（s2）+ 1.3 MiB（q_out 的 21 块）+ 约 90 KiB（q_rope_out 683 行 × 128 B）+ 约 7 KiB（cache）。

### 4.5 内存管理：L0C / L1 / UB 容量验证

| 缓冲 | 容量 | 本文例子的占用 | 算式 |
|---|---|---|---|
| L0C（每个 Cube 核） | 128 KiB | mm1 96 KiB；mm2/mm3 128 KiB | $m_0 \times n_0 \times 4$ B |
| L1（每个 Cube 核） | 512 KiB，反量化路径扣除 bias 2 KiB + scale 4 KiB | mm1 每 k 步 176 KiB；mm2 192 KiB；mm3 192 KiB | $(m_0 + n_0) \times k_0 \times 1$ B，ping-pong 后 $\times 2$ 仍在 512 KiB 内 |
| UB（每个向量核） | 192 KiB（`UB_SIZE = 196352` B） | RoPE 阶段每行 2688 B × 73 行 = 196,224 B ≈ 191.6 KiB，占 99.9% | `allSize × maxNPerLoopForUb` |
| workspace（全局） | 144 MiB + 系统预留 | 实际 s1 1.75 MiB、s2 12 MiB、s3 1.03 MiB | $3 \times \max(S1..S4)$ |

mm2 和 mm3 的 L0C 正好占满 128 KiB，这是 `GetTileSize()` 剔除条件的边界，说明这两个 matmul 是"L0C 受限"的切法；mm1 只有 96 KiB，是 `UpdateTileSize()` 为了让 22 个核都有活而主动把 n0 从 128 降到 96 的结果。

## 5. 性能设计

**Cube / Vector 流水。** 三个 matmul 和四个向量阶段不是串行的，而是通过事件 ID 交错：Vector 做完 rmsNormQuant1 后 Cube 才能跑 mm1；Cube 跑完 mm1 发 `MM1QUANT`，Vector 才能读 s3 做 rmsNormQuant2 和 K 通路；Vector 做完 rmsNormQuant2 发 `MM2QUANT`，Cube 才能跑 mm2。`FftsCrossCoreSync` 负责同一 block 内 Cube 与 Vector 之间的同步，`CrossCoreSetFlag<0x2>` 把事件广播给另一侧。

**INT8 权重 + 在线反量化。** `wdqkv` 和 `wuq` 以 INT8 存放， activations 也量化成 INT8，Cube 做的是 INT8 × INT8 → INT32 的 Mmad，累加结果加 INT32 bias、乘 INT64 descale 后转 FP16 写出。好处是 L1 和 L2 的带宽减半、Mmad 吞吐翻倍；代价是每个 token 的第一次 RMSNorm 后必须量化，所以 `rmsNormQuant1` 的输出直接是 INT8。

**Swizzle。** `Swizzle()` 在 1 到 blockDim 之间找一个宽度 $i$，让相邻的 $i$ 个核读同一批 A 块、不同的 B 块（或反过来），减少 L2 到 L1 的重复搬运。本文例子三个 matmul 都选了 `swizzleDirect = 1`（Nz 方向），mm1/mm2 的 `swizzleCount = 8`。

**RoPE 的掩码复用。** `ExpandNeg` 构造的 $[-1, +1]$ 掩码每次循环复用，cos/sin 按 token 广播给 128 个 head——和第 01 篇"把代价从循环内移到循环外"是同一个思路。

## 6. 概述：稀疏注意力流程中的 indexer 与 sparse attention

MLA 解决的是"KV Cache 太大"，稀疏注意力解决的是"注意力计算量随上下文线性增长"。DeepSeek 的 DSA（DeepSeek Sparse Attention）用一个小型的 indexer 给每个 query 挑出最相关的若干 key 位置，再让注意力只算这些位置。ops-transformer 里对应两个算子，加上 `mla_prolog_v2` 的演进，一起放在下面这张图里：

```mermaid
flowchart LR
    X["hidden_state [tokenNum, 7168]"] --> P["mla_preprocess (本篇精读)"]
    P --> QC["q_out [T,128,512] + q_rope_out [T,128,64]"]
    P --> KC["kv_cache [192,128,1,576] + kr_cache [192,128,1,64]"]
    KC --> LI["lightning_indexer: 对每个 query 算 ReLU(q_idx k_idx^T) 加权求和后取 Top-k"]
    LI --> IDX["sparse_indices [B, S1, 1, sparse_count] INT32"]
    QC --> SFA["sparse_flash_attention: attention_mode=2 (MLA-absorb)"]
    KC --> SFA
    IDX --> SFA
    SFA --> OUT["attention_out [B, S1, 128, 512]"]
```

### 6.1 `lightning_indexer`：选 top-k 位置

`attention/lightning_indexer/README.md` 给出的公式是 $\mathrm{Indices} = \text{Top-}k\{ [1]_{1 \times g} @ [ (W @ [1]_{1 \times S_k}) \odot \mathrm{ReLU}(Q_{index} @ K_{index}^T) ] \}$，其中 $Q_{index} \in \mathbb{R}^{g \times d}$、$K_{index} \in \mathbb{R}^{S_k \times d}$、$W \in \mathbb{R}^{g \times 1}$，$g$ 是 GQA 的 group size，$d = 128$。通俗地说：把一个 query group 里 $g$ 个头的 index query 与 $S_k$ 个 index key 做点积、过 ReLU、按 $W$ 加权求和，得到每个 key 位置的重要性分数，取前 `sparse_count` 个（默认 2048，支持 1~2048 及 3072~8192 几档）。输入 `query [B, S1, N1, 128]`、`key [block_count, block_size, 1, 128]`（PageAttention 布局）、`weights [B, S1, N1]`，输出 `sparse_indices [B, S1, 1, sparse_count]` INT32。它是一个独立的小注意力，用 FP16/BF16 计算，和 MLA 的主注意力共享同一份 PagedAttention 的 key 存储。

### 6.2 `sparse_flash_attention`：只算被选中的 KV 块

`attention/sparse_flash_attention/README.md` 的公式是 $\mathrm{softmax}(Q @ \tilde{K}^T / \sqrt{d_k}) @ \tilde{V}$，其中 $\tilde{K}, \tilde{V}$ 是"基于某种选择算法（如 `lightning_indexer`）得到的重要性较高的 Key 和 Value"。关键参数：`sparse_indices [B, Q_S, KV_N, sparse_size]` INT32，就是 indexer 的输出；`sparse_block_size` 取 1 时是 token 级稀疏，取 2~128 时是块级稀疏；`attention_mode = 2` 表示 **MLA-absorb 模式**——"将 query 和 key 的 nope 部分分别和 query_rope 和 key_rope 的 rope 部分沿头维度（D）拼接，合并形成最终的 query 和 key 用于后续计算，且 key 和 value 共享同一份底层张量数据"。这正对应 §1.2 的吸收公式：`query [B, S1, 128, 512]` 是 $W^{UK}_i q^{UQ}$，`query_rope [B, S1, 128, 64]` 是 $q^R$，`key/value [B, S2, 1, 512]` 是 $c^{KV}$（K、V 同一份），`key_rope [B, S2, 1, 64]` 是 $k^R$。README 示例的 `scale_value = 0.041666… = 1/24 = 1/\sqrt{576}`，576 = 512 + 64，是拼接后的 Q/K 维度。

### 6.3 `mla_prolog_v2`：同一数学的另一种切法

`attention/mla_prolog_v2/README.md` 描述的是同一套 MLA 前处理，但权重拆成四块：`weight_dq`（$W^{DQ}$）、`weight_uq_qr`（$W^{UQ}$ 与 $W^{QR}$）、`weight_uk`（$W^{UK}$）、`weight_dkv_kr`（$W^{DKV}$ 与 $W^{KR}$），不再是融合的 `wdqkv`；Q 路的 RoPE 权重 $W^{QR}$ 显式出现，K 路的 $W^{KR}$ 直接作用于 $x$ 而不是经过 RMSNorm。它复用了 `MlaTilingData`（`mla_preprocess_tilingdata.h:100` 的 `REGISTER_TILING_DATA_CLASS(MlaPreprocessV2, MlaTilingData)`）。本文不展开其 kernel。

四个算子在 MLA 推理流程中的位置一览：

| 算子 | 阶段 | 主要输入 | 主要输出 | 一句话 |
|---|---|---|---|---|
| `mla_preprocess` | 每层注意力的前处理（prefill/decode 都跑） | `hidden_state [tokenNum, 7168]`、`wdqkv`/`wuq`/`wuk` | `q_out [T, 128, 512]`、`q_rope_out [T, 128, 64]`、写 cache | 本篇精读；Cube + Vector 协同 |
| `mla_prolog_v2` | 同上，权重拆分版 | `hidden_state`、`weight_dq`/`weight_uq_qr`/`weight_uk`/`weight_dkv_kr` | 同上 | 同一数学，不同切法；复用同一 TilingData |
| `lightning_indexer` | 注意力之前，为每个 query 选位置 | `query [B, S1, N1, 128]`、`key [block_count, block_size, 1, 128]`、`weights` | `sparse_indices [B, S1, 1, sparse_count]` INT32 | 轻量 index 注意力 + Top-k |
| `sparse_flash_attention` | 注意力本体（MLA-absorb） | `query [B, S1, 128, 512]`、`query_rope`、`key/value [B, S2, 1, 512]`、`key_rope`、`sparse_indices` | `attention_out [B, S1, 128, 512]` | 只对被选中的 KV 块做 softmax(QKᵀ/√d)V |

从这张表可以看出 preprocess 的输出 shape 是按 sparse attention 的输入 shape"反向设计"的：`q_out` 的 512 列就是 absorb 后的 Q nope，`q_rope_out` 的 64 列单独一份，cache 里 512 + 64 的两段分别对应 `key/value` 和 `key_rope`——三个算子之间不需要任何 reshape 或拼接算子。

## 7. 调用与测试

aclnn 两段式接口有 24 个输入、13 个属性、4 个输出（`docs/aclnnMlaPreprocess.md:70-121`），`examples/test_aclnn_mla_preprocess.cpp:215-264` 的调用骨架（节选）：

```cpp
int64_t tokenNum = 8;  int64_t hiddenNum = 7168;  int64_t headNum = 32;
int64_t blockNum = 192;  int64_t blockSize = 128;  int64_t cacheMode = 1;  int64_t quantMode = 0;
std::vector<int64_t> wdqkvShape = {2112, hiddenNum};
std::vector<int64_t> wuqShape = {headNum * 192, 1536};
std::vector<int64_t> wukShape = {headNum, 128, 512};
std::vector<int64_t> qOutShape = {tokenNum, headNum, 576};   // 示例按 cacheMode 0 的 shape 申请，运行时按 cacheMode 1 推导
// ... 创建 aclTensor，NZ 格式的三个变量先 TransToNZShape ...
ret = aclnnMlaPreprocessGetWorkspaceSize(input, gamma0, /* ... */ cacheMode, quantMode, doRmsNorm, wdkvSplitCount,
                                         qOut, kvCacheOut, qRopeOut, krCacheOut, &workspaceSize, &executor);
ret = aclnnMlaPreprocess(workspaceAddr, workspaceSize, executor, stream);
```

测试分三层：`tests/ut/op_host/test_mla_preprocess_tiling.cpp` 用 `tokenNum = 8, hiddenNum = 7168, headNum = 32, cacheMode = 1` 构造 `TilingContext`，断言 `expectTilingKey = 56UL`；`test_mla_preprocess_infershape.cpp` 用同一组参数验证输出 shape；`tests/ut/op_kernel/test_mla_preprocess.cpp` 在 Simulator 或真实设备上以 `ICPU_SET_TILING_KEY(56)` 跑 kernel，缓冲区大小按 `2112 * hiddenNum * sizeof(int8_t)`、`headNum * 192 * 1536 * sizeof(int8_t)` 等公式分配，并与 golden 比对。

## 8. 面试与工作中怎么讲这个算子

**Q1：MLA 为什么能把 KV Cache 压缩这么多？压缩的代价是什么？**
A：所有头共享一个低秩向量 $c^{KV} \in \mathbb{R}^{512}$ 和一个 RoPE 向量 $k^R \in \mathbb{R}^{64}$，缓存 576 个元素而不是 128 头 × 320 = 40960 个（§1.3，71×）。代价是注意力打分前 Q 的 nope 部分要乘 $W^{UK}$ 吸收到 512 维空间（`q_out [T, 128, 512]`），而且 nope 和 rope 必须分开存、分开算。

**Q2：这个算子融合了哪些步骤？为什么要融合？**
A：RMSNorm + INT8 量化（两次）、三次矩阵乘（`wdqkv`、`wuq`、`wuk`）、两次 RoPE、按 `slot_mapping` 写 PagedAttention cache（§4.2）。融合后 `tokenNum × 7168` 的隐状态只从 GM 读一次，所有中间量（$x_q$、$q_c$、mm 输出）都留在 workspace 或片上缓冲；而且 Cube 做矩阵乘的同时 Vector 可以做归一化和 RoPE，两种核都吃饱。

**Q3：Tiling key 是怎么编码的？56 代表什么？**
A：8 位位域：BF16 占 bit7，cacheMode 占 bit6-5，三个权重是否 NZ 各占一位，quantMode 占 bit1-0；BF16 权重不量化时再加 1000（§2.3）。56 = cacheMode 1 + wdqkv NZ + wuq NZ，对应 `MLAOperation<CACHE_MODE_KROPE_CTKV, NZ, NZ, ND>`。

**Q4：三个 matmul 分别是什么，为什么第三个要按 head 分 batch？**
A：mm1 是 $x_q \cdot W^{DQKV}$（K = 7168，N = 2112），mm2 是 $q_c \cdot W^{UQ}$（K = 1536，N = headNum × 192），mm3 是每个头的 $q^{nope}_i \cdot W^{UK}_i$（K = 128，N = 512）。$W^{UK}$ 是逐头的 `[128, 512]`，所以 mm3 构造成 `numBatch = headNum`，让每个 batch 独立切分（§3.3 表）。

**Q5：`lightning_indexer` 和 `sparse_flash_attention` 在整个推理流程里处于什么位置？**
A：preprocess 产出 Q 和压缩 KV cache 之后，indexer 对每个 query 算一遍轻量的 index 注意力并取 top-k 位置，输出 `sparse_indices`；sparse attention 以 `attention_mode = 2`（MLA-absorb）只对这些位置做注意力，K/V 共用 512 维的 $c^{KV}$、另加 64 维 rope（§6）。二者组合把注意力的计算量从 $O(S_k)$ 降到 $O(\text{sparse\_count})$。

## 9. 参考资料

- 仓库与文档：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md)
- 本篇算子：[mla_preprocess README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/mla_preprocess/README.md) · [aclnnMlaPreprocess](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/mla_preprocess/docs/aclnnMlaPreprocess.md) · [mla_preprocess_tiling.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/mla_preprocess/op_host/mla_preprocess_tiling.cpp) · [mla_preprocess_fp16.h](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/mla_preprocess/op_kernel/mla_preprocess_fp16.h)
- 概述算子：[lightning_indexer README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/lightning_indexer/README.md) · [sparse_flash_attention README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/sparse_flash_attention/README.md) · [mla_prolog_v2 README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/mla_prolog_v2/README.md)
- 论文：[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)（MLA）· [Native Sparse Attention](https://arxiv.org/abs/2502.11089)（稀疏注意力）

<!-- 事实核对记录
1. tiling key 位编码与 +1000 偏移：attention/mla_preprocess/op_host/mla_preprocess_tiling.cpp:459-468（inDtype==BF16 → cacheMode 2bit → wdqkv/wuq/wuq NZ 各 1bit → quantMode 2bit；!doRmsQuant 时 +1000）。UT 断言 expectTilingKey = 56UL：tests/ut/op_host/test_mla_preprocess_tiling.cpp:114。
2. 三个 matmul 的 M/K/N：mla_preprocess_tiling.cpp:656-661（mm1: 1,N,hiddenSize,2112；mm2: 1,N,1536,headNum*192；mm3: headNum,N,128,512）；常量 HIDDEN_STRATE_MM=2112 / ROPE=192 / RMS=1536 / CONCAT_SIZE=512 / HEADDIM=64：同文件 :36-41。
3. kernel 入口 key 56 → MLAOperation<CACHE_MODE_KROPE_CTKV, NZ, NZ, ND>：op_kernel/mla_preprocess.cpp:158-165；cacheMode 枚举常量：op_kernel/mla_preprocess_fp16.h:59-62；Init 中 mm_w8a8_1/mm_w8a8_2/mm_ein_sum 的 A/B/C 绑定：mla_preprocess_fp16.h:2177-2216。
4. K 通路 slot 偏移 slot*512 / slot*64、slot==-1 跳过、只乘 gamma：mla_preprocess_fp16.h:2291-2331；Q 通路 qOffset = startHead*192 + 128 与 ExpandNeg 掩码：同文件 :316, :356-379, :385-392。
5. workspace 公式与 3x/4x 系数：mla_preprocess_tiling.cpp:477-503；RopeConcatTiling 的 allSize 公式与 maxNPerLoopForUb：同文件 :363-367。
6. lightning_indexer 公式、sparse_count 默认 2048、输出 shape：attention/lightning_indexer/README.md:20-24, :60, :75；sparse_flash_attention attention_mode=2 定义与 D=512/64 约束、示例 scale_value：attention/sparse_flash_attention/README.md:73, :87, :103。
7. 约束 tokenNum 0~256、hiddenSize 2048~10240、headNum 16/32/64/128、blockNum 192、blockSize 128：attention/mla_preprocess/README.md:365-371。
未确认项：(a) README 称 wdqDim 仅支持 1536 而 def.cpp 默认 128；(b) README cacheMode 1 的 kvCache 为 512 维而 UT/example 传 576；(c) workspace S4 按 INT64 预留的设计意图；(d) RopeConcatTiling 中 set_lCoreRun(nlCoreRun) 与注释"尾核运算head数"不一致。
-->
