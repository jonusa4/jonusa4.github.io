---
title: ops-transformer 算子精读（06）：推理注意力与 KV Cache——prefill/decode 双场景与分页存储
date: 2026-12-14 13:00:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, Attention, KV Cache, PagedAttention, 推理]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）阅读源码整理。所有代码片段均直接摘自仓库，文中的文件路径相对于仓库根目录。按系列指南 §5.5，这个 24.7k 行的大算子只讲主路径：tiling 入口 + decode（S_q=1）走的 IFA 路径 + 一个代表性的 decode kernel 头文件；其余路径用表格概括。读不到或未经验证的内容明确标注"待确认"。

## 0. 为什么讲这个算子（岗位视角）

第 03 篇讲的 `flash_attention_score` 是训练场景：Q、K、V 都是本层现算的、shape 对称的稠密张量，一次前向把 S×S 的注意力矩阵分块算完。到了推理场景，问题变了：K、V 不再现算，而是从 **KV Cache** 里读；序列每生成一个 token 就长一截；decode 阶段 Q 只有 1 行。这三件事把注意力的工程问题从"怎么分块算 S×S"变成了"**怎么高效地读一堆不连续的内存，并且只算 1×S_kv**"。

`fused_infer_attention_score` 就是 ops-transformer 对这个问题的回答。它是推理引擎（如 MindIE / vLLM 类框架）在 昇腾上做自回归解码时真正调用的算子，也是把 **PagedAttention** 的 KV 分页存储、**GQA** 的分组共享、**prefill / decode 双场景**三件事塞进同一个 aclnn 接口的"融合入口"。

| 岗位 JD 关键词 | 本算子对应的技术点 | 本文对应章节 |
|---|---|---|
| FlashAttention / FlashDecoding | S_q=1 时 B×N1 任务数太少，S_kv 需要切分到多核（FlashDecode） | §3.3、§5 |
| PagedAttention / KV Cache 管理 | `block_table` + `block_size` + `actual_seq_lengths_kv` 三件套；kernel 中 `getKVOffset` 的地址翻译 | §1.3、§4.3 |
| GQA / MQA | `num_key_value_heads` 整除 `num_heads`；一组 Q 头共享一份 K/V | §1.3、§4.4 |
| Tiling 设计 | 同一算子按 S_q 路由到 IFA（decode）/ PFA（prefill）/ FAI（split-fuse）三套 tiling | §2.3、§3.2 |
| 内存带宽优化 | decode 是典型 memory-bound：每步读 4 MB、算 8 MFLOP | §4.4、§5 |
| 算子接口与约束 | 50 多个输入、`sparseMode` 枚举、PA 的 blockSize 对齐约束 | §1.1、§6 |

## 1. 算子是什么

### 1.1 基本信息

| 项目 | 内容 | 来源 |
|---|---|---|
| 算子名 | `FusedInferAttentionScore`（aclnn 接口有 V1~V5 五个版本，README 示例走 V4） | `attention/fused_infer_attention_score/README.md` |
| 类别 | 推理场景 FlashAttention：同时支持 prefill（PromptFlashAttention）与 decode（IncreFlashAttention） | README「功能说明」 |
| query dtype | FLOAT16 / BFLOAT16 / INT8 | README 参数表 |
| key / value dtype | FLOAT16 / BFLOAT16 / INT8 / INT4 | README 参数表 |
| 芯片 | Ascend 950PR/950DT、Atlas A3 训练/推理、Atlas A2 训练/推理 支持；200I/500 A2、Atlas 推理/训练系列 不支持 | README 产品支持表 |
| 输入 layout | BSH、BSND、TND、BNSD、NTD、BSH_BNSD、BSND_BNSD、BNSD_BSND、NTD_TND、BSH_NBSD、BSND_NBSD、BNSD_NBSD | `docs/aclnnFusedInferAttentionScoreV4.md` |
| 输出 | `attentionOut`（shape 跟随 query，D 维跟随 value）、`softmaxLse`（可选，FLOAT32，`[B,N,Q_S,1]`） | 同上 |

算子定义在 `op_host/fused_infer_attention_score_def.cpp`，输入有 32 个、属性 16 个，其中和本文直接相关的是 `block_table` 输入和 `block_size` 属性：

```cpp
// attention/fused_infer_attention_score/op_host/fused_infer_attention_score_def.cpp:281
this->Input("block_table")
    .ParamType(OPTIONAL)
    .DataTypeList({ge::DT_INT32})
    .FormatList({ge::FORMAT_ND})
    .AutoContiguous();
// ...
// attention/fused_infer_attention_score/op_host/fused_infer_attention_score_def.cpp:544
this->Attr("num_heads").AttrType(REQUIRED).Int(1);
this->Attr("scale").AttrType(OPTIONAL).Float(1.0);
this->Attr("input_layout").AttrType(OPTIONAL).String("BSH");
this->Attr("num_key_value_heads").AttrType(OPTIONAL).Int(0);
this->Attr("sparse_mode").AttrType(OPTIONAL).Int(0);
this->Attr("inner_precise").AttrType(OPTIONAL).Int(1);
this->Attr("block_size").AttrType(OPTIONAL).Int(0);
```

注意三个默认值：`num_key_value_heads = 0` 表示"不传则等于 `num_heads`"（即 MHA）；`block_size = 0` 表示不走 PagedAttention；`input_layout` 默认 BSH。

### 1.2 数学定义

数学上和训练注意力完全一样，只是 Q 的长度和 K/V 的长度不再相等。设 Q 的长度为 $S_q$、K/V 的有效长度为 $S_{kv}$，对第 $b$ 个 batch、第 $n$ 个 Q 头：

$$ O_{b,n} = \mathrm{Softmax}\left(\frac{Q_{b,n} K_{b,g(n)}^{\top}}{\sqrt{d}} + M\right) V_{b,g(n)} $$

其中 $g(n) = n \bmod N_1$ 是 GQA 的分组映射（$N_1$ 为 KV 头数，一组 $G = N_2 / N_1$ 个 Q 头共享同一个 KV 头），$M$ 是可选的 attention mask。decode 时 $S_q = 1$，上式退化为一个 $1 \times S_{kv}$ 的向量与 $S_{kv} \times d$ 矩阵的乘法。

### 1.3 贯穿全文的 shape 例子

全文用两组 shape，都取 GQA（$N_2 = 32$ 个 Q 头、$N_1 = 8$ 个 KV 头，$G = 4$）、D=128、BF16/FP16（2 字节），与系列指南推荐值一致：

**decode 例（主例）**：B=1，$S_q$=1，$S_{kv}$=1024，`block_size`=128，走 PagedAttention。

**prefill 例（对照）**：B=1，$S_q$=1024，$S_{kv}$=1024，不走 PagedAttention。

<div style="display:flex;gap:4px;align-items:center;margin:8px 0;flex-wrap:wrap;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">decode: query [1, 32, 1, 128] = 8 KB</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">key cache [BlockNum, 128, 8, 128]</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">actualSeqLengthsKv = [1024]</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">attentionOut [1, 32, 1, 128] = 8 KB</span>
</div>

<div style="display:flex;gap:4px;align-items:center;margin:8px 0;flex-wrap:wrap;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">prefill: query [1, 32, 1024, 128] = 8 MB</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">key [1, 8, 1024, 128] = 2 MB</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">value [1, 8, 1024, 128] = 2 MB</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">attentionOut [1, 32, 1024, 128] = 8 MB</span>
</div>

先把 decode 例的 KV Cache 算清楚，后面所有 Tiling 数字都从这里来：

| 量 | 算式 | 结果 |
|---|---|---|
| 每个 block 存多少 K | block_size × N1 × D × 2 B = 128 × 8 × 128 × 2 | 262,144 B = **256 KB**（V 同样 256 KB） |
| 这条序列需要几个 block | ceil(S_kv / block_size) = ceil(1024 / 128) | **8 个 block** |
| 这条序列的 K Cache 总量 | 8 × 256 KB | **2 MB**（V 也是 2 MB，合计 4 MB） |
| key / value 张量的 shape（BnNBsD 布局） | [BlockNum, block_size, N1, D]，BlockNum ≥ 8 | 本例至少 [8, 128, 8, 128] |
| `block_table` shape | [B, maxBlockNumPerSeq] = [1, 8]，INT32 | 32 B |
| `actual_seq_lengths_kv` | [B] = [1]，INT64 | 8 B |
| **每步 decode 要读的 K/V** | 2 MB + 2 MB | **4 MB** |
| 每步 decode 的计算量 | 2 × B × N2 × S_q × S_kv × D × 2（QK^T 与 PV 各一次） | 2 × 32 × 1024 × 128 × 2 ≈ **16.8 MFLOP** |

每步读 4 MB、算 16.8 MFLOP——算术密度约 4 FLOP/B，是典型的 **memory-bound** 算子。这就是为什么 decode 的性能优化重点在"少搬、搬得连续、多核分担"，而不是"怎么把 Cube 喂饱"。

KV Cache 的分页存储可以用色块直观看出来。下面第一行是 `block_table[0]` 的 8 个条目（逻辑块号 → 物理块号），第二行是物理 block 池：属于这条序列的 8 个 block 散落在池子的不同位置，彼此并不相邻（块号仅作示意）：

<div style="margin:10px 0;">
<div style="font-size:13px;color:#555;margin-bottom:4px;">block_table[0]：逻辑块 i → 物理块 block_table[i]</div>
<div style="display:flex;gap:4px;margin-bottom:8px;">
  <span style="background:#bbdefb;padding:6px 10px;border-radius:4px;">逻辑块 0 → 物理块 17</span>
  <span style="background:#c8e6c9;padding:6px 10px;border-radius:4px;">逻辑块 1 → 物理块 3</span>
  <span style="background:#ffe0b2;padding:6px 10px;border-radius:4px;">逻辑块 2 → 物理块 42</span>
  <span style="background:#f8bbd0;padding:6px 10px;border-radius:4px;">逻辑块 3 → 物理块 9</span>
  <span style="background:#d1c4e9;padding:6px 10px;border-radius:4px;">逻辑块 4 → 物理块 100</span>
  <span style="background:#b2dfdb;padding:6px 10px;border-radius:4px;">逻辑块 5 → 物理块 5</span>
  <span style="background:#fff59d;padding:6px 10px;border-radius:4px;">逻辑块 6 → 物理块 61</span>
  <span style="background:#ffccbc;padding:6px 10px;border-radius:4px;">逻辑块 7 → 物理块 88</span>
</div>
<div style="font-size:13px;color:#555;margin-bottom:4px;">GM 中的物理 block 池（每个 block 256 KB K + 256 KB V，按 BnNBsD 存 8 个 KV 头 × 128 个 token × 128 维）</div>
<div style="display:flex;gap:3px;flex-wrap:wrap;font-size:12px;">
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">块 0</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">块 1</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">块 2</span>
  <span style="background:#c8e6c9;padding:6px 8px;border-radius:3px;">块 3</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">块 4</span>
  <span style="background:#b2dfdb;padding:6px 8px;border-radius:3px;">块 5</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">块 6</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">…</span>
  <span style="background:#f8bbd0;padding:6px 8px;border-radius:3px;">块 9</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">…</span>
  <span style="background:#bbdefb;padding:6px 8px;border-radius:3px;">块 17</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">…</span>
  <span style="background:#ffe0b2;padding:6px 8px;border-radius:3px;">块 42</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">…</span>
  <span style="background:#fff59d;padding:6px 8px;border-radius:3px;">块 61</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">…</span>
  <span style="background:#ffccbc;padding:6px 8px;border-radius:3px;">块 88</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">…</span>
  <span style="background:#d1c4e9;padding:6px 8px;border-radius:3px;">块 100</span>
  <span style="background:#eeeeee;padding:6px 8px;border-radius:3px;color:#999;">…</span>
</div>
</div>

kernel 读第 i 个逻辑块时，按 `block_table[i]` 跳到对应颜色的物理块，再把 128 个 token 整块搬进 L1——8 次这样的搬运拼出逻辑上连续的 1024 行 K/V。下面的图把这条"逻辑序列 → block 表 → 物理 block → L1 连续块"的 gather 链路和对照的 `gather_pa_kv_cache` 算子画在一起：

```mermaid
flowchart LR
    subgraph LOGIC["逻辑视角: 一条序列 1024 个 token"]
        L["token 0 到 1023, 连续"]
    end
    subgraph TABLE["block_table 与 seqLens"]
        BT["block_table 行 0: 8 个 INT32, 本例 17, 3, 42, 9, 100, 5, 61, 88"]
        SL["actual_seq_lengths_kv = 1024, 决定只读 8 个 block"]
    end
    subgraph POOL["GM 物理 block 池 BnNBsD: BlockNum x 128 x 8 x 128"]
        P17["物理块 17"]
        P3["物理块 3"]
        P42["物理块 42"]
        P9["物理块 9"]
        PDOT["其他 4 个物理块"]
        OTHER["属于其他序列的块"]
    end
    subgraph KERNEL["fused_infer_attention_score 的做法: 融合 gather"]
        G1["getKVOffset: blockTable[i] x 128 x 1024 元素"]
        L1["L1 中拼成连续的 512 行 K 块, 供 MM1"]
    end
    subgraph STANDALONE["gather_pa_kv_cache 的做法: 独立算子"]
        GR["输出连续 keyRef 8931 x 16 x 144 形状的 K"]
    end
    L --> BT
    BT --> G1
    SL --> G1
    P17 --> G1
    P3 --> G1
    P42 --> G1
    P9 --> G1
    PDOT --> G1
    G1 --> L1
    BT -. 同样的 blockTables 语义 .-> GR
    P17 -.-> GR
    GR -. 再喂给不认识 PA 的算子 .-> L1
```

两者用的是同一套 `blockTables` 语义（接口文档对 `block_table` 的描述就是"PagedAttention 中 KV 存储使用的 block 映射表"），区别在于融合算子把 gather 融进了 MM1/MM2 的搬运，而独立算子要先在 GM 里物化一份连续的 K/V。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：训练注意力（第 03 篇）里 Q、K、V 大小相当，都是 S×S 级的计算；推理 decode 里 Q 只有 1 行，计算量塌缩成 O(S_kv×D)，但 K/V 的读取量一点没少。<b>瓶颈从 Cube 变成了 MTE2（搬数）</b>，这决定了后面 Tiling 的分核逻辑完全不同。
</div>

## 2. 工程结构

### 2.1 目录结构（只列关键文件）

```text
attention/fused_infer_attention_score/
├── op_host/
│   ├── fused_infer_attention_score_def.cpp            # 算子定义：32 个输入 + 16 个属性
│   ├── fused_infer_attention_score_infershape.cpp     # 输出 shape 推导（跟随 query，D 跟随 value）
│   ├── fused_infer_attention_score_tiling.cpp         # Tiling 入口：路由到 FAI / IFA / PFA 三套 tiling
│   ├── fused_infer_attention_score_tiling.h           # TilingData 结构体（11 个子结构）
│   ├── fused_infer_attention_score_tiling_index.h     # 输入/属性下标常量（BLOCK_TABLE_INDEX = 14 等）
│   ├── flash_attention_infer_tiling.h                 # FAI（split-fuse）路径的 tiling 与 tiling key
│   ├── arch32/ arch35/                                # Ascend 950 的独立 tiling 实现（本文不展开）
│   └── op_api/aclnn_fused_infer_attention_score_v*.cpp # V1~V5 的 aclnn 两段式接口
├── op_kernel/
│   ├── fused_infer_attention_score.cpp                # kernel 入口：按 tiling key 区间分发到三个子算子
│   ├── fused_infer_attention_score_tilingkey.h        # 三个 key 区间的边界常量
│   ├── flash_attention_regular_decode.h               # FAI 路径的 decode kernel（本文的代表性 kernel）
│   ├── flash_attention_regular.h                      # FAI 路径的 prefill kernel
│   ├── attn_infra/gemm/block/block_mmad_qk.hpp        # MM1（QK^T）的分块搬运，含 PagedAttention 地址翻译
│   └── kernel_common.hpp                              # Q_TILE_CEIL / MAX_KV_STACK_LEN 等常量
├── docs/aclnnFusedInferAttentionScoreV4.md            # 接口文档（2400 行，参数约束的真值）
└── examples/test_aclnn_fused_infer_attention_score.cpp
```

一个重要的工程事实：decode 路径的 tiling 和 kernel **不在本目录里**，而是直接复用 `attention/incre_flash_attention/`（IFA，增量推理）和 `attention/prompt_flash_attention/`（PFA，prompt 推理）两个算子的实现。`fused_infer_attention_score` 做的事情是：统一接口、检查参数、决定走哪条路、把 tiling context 转换成子算子的 context。

### 2.2 调用链路

```mermaid
flowchart TD
    A["用户代码: aclnnFusedInferAttentionScoreV4GetWorkspaceSize"] --> B["op_api/aclnn_fused_infer_attention_score_v4.cpp: 参数校验"]
    B --> C["框架触发 Infershape: attentionOut 跟随 query, D 跟随 value"]
    C --> D["TilingFusedInferAttentionScore (op_host/..._tiling.cpp:2084)"]
    D --> E{"block_table 是否存在? isPageAttention"}
    E --> F["IsUsingFAI: 仅 TND 布局且 D 不超过 256"]
    E --> G["IsUsingIFA: IsGqaIfa 要求 queryS == 1 (BSH/BNSD/BSND...)"]
    E --> H["否则: TilingProcess4PFA (prefill)"]
    F -->|"key 落在 5e18 区间"| I["FAI split-fuse kernel: flash_attention_interface.cpp"]
    G -->|"key 落在 1e17 区间"| J["IFA tiling: incre_flash_attention_tiling.cpp IFATiling::DoSubOpTiling"]
    H -->|"key 落在 1e18 区间, 本例 7 加 1e18"| K["PFA tiling: prompt_flash_attention_tiling.cpp"]
    J --> L["incre_flash_attention_FIAS_arch32 (op_kernel 入口 else 分支)"]
    K --> M["prompt_flash_attention_FIAS_arch32"]
    L --> N["AI Core: 按 block_table gather K/V, MM1, online softmax, MM2, 写 O"]
    M --> N
    I --> N
```

图里出现三次的"key"是 tiling key，device 侧入口 `op_kernel/fused_infer_attention_score.cpp` 就是用 key 的**区间**而不是精确值来分发的：

```cpp
// attention/fused_infer_attention_score/op_kernel/fused_infer_attention_score.cpp:644
} else if (TILING_KEY_VAR >= PFA_FlAG_TILING) {
    prompt_flash_attention_FIAS_arch32(query, key, value, pse_shift, attenMask, actualSeqLengths,
                                actualSeqLengthsKV, /* ... 省略量化与 rope 参数 ... */
                                antiquantOffset, blocktable, queryPaddingSize, kvPaddingSize,
                                /* ... */, attentionOut, softmaxLse, workspace, tiling);
} else if (TILING_KEY_VAR >= FIA_FLAG_TILING) {
    fused_infer_attention(query, key, value, /* ... 省略 ... */,
                            learnableSink, attentionOut, softmaxLse, workspace, tiling);
} else {
    incre_flash_attention_FIAS_arch32(query, key, value, pse_shift, attenMask, actualSeqLengths,
                            actualSeqLengthsKV, /* ... 省略 ... */
                            antiquantOffset, blocktable, queryPaddingSize, kvPaddingSize,
                            /* ... */, attentionOut, softmaxLse, workspace, tiling);
}
```

### 2.3 Host 与 Device 的契约：TilingData + TilingKey

**TilingKey 的编码规则**是"用数量级分家"：

```cpp
// attention/fused_infer_attention_score/op_kernel/fused_infer_attention_score_tilingkey.h:17
#define PFA_FlAG_TILING 1000000000000000000   // 1e18：prefill（PFA）路径
#define FIA_FLAG_TILING 100000000000000000    // 1e17：decode（IFA）路径
#define FAI_FLAG_TILING 5000000000000000000   // 5e18：split-fuse（FAI）路径
```

- **PFA 路径**：`TilingProcess4PFA` 里 `tilingKey = 7 + 1e18 = 1000000000000000007`，然后 `SetTilingKey` / `SetBlockDim`（`fused_infer_attention_score_tiling.cpp:918-925`）。
- **IFA 路径**：由 `IFATiling::GenTilingKey()` 生成，`baseOffset = modeVal × IFA_TILINGKEYOFFSET + perfMode × IFA_PERF_MODE_TILINGKEYOFFSET`，再叠加 layout / dtype / **paVal** 等字段；其中 `paVal = pageAttentionFlag_ ? 2 : 0`（`incre_flash_attention_tiling.cpp:3409-3466`）。也就是说 **PagedAttention 是 tiling key 的一个比特位**，device 侧据此选择带 `PAGED_CACHE_FLAG` 的 kernel 模板。

**TilingData 结构**在 `op_host/fused_infer_attention_score_tiling.h`，由 11 个子结构组成。和 KV Cache 直接相关的两个：

```cpp
// attention/fused_infer_attention_score/op_host/fused_infer_attention_score_tiling.h:58
// PageAttention 参数
BEGIN_TILING_DATA_DEF(FusedInferAttentionPageAttentionParams)
TILING_DATA_FIELD_DEF(uint32_t, blockSize)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerBatch)
END_TILING_DATA_DEF
// ...
// attention/fused_infer_attention_score/op_host/fused_infer_attention_score_tiling.h:94
// 外切分核参数
BEGIN_TILING_DATA_DEF(FusedInferAttentionOuterSplitParams)
TILING_DATA_FIELD_DEF_ARR(uint32_t, FIA_MAX_AIC_CORE_NUM, bN2End)   // 每个核处理到第几个 (b, n2)
TILING_DATA_FIELD_DEF_ARR(uint32_t, FIA_MAX_AIC_CORE_NUM, gS1End)   // 每个核处理到 S1 的哪个位置
TILING_DATA_FIELD_DEF_ARR(uint32_t, FIA_MAX_AIC_CORE_NUM, s2End)    // 每个核处理到 S2（KV 长度）的哪个位置
END_TILING_DATA_DEF
```

`bN2End` / `gS1End` / `s2End` 三个长度为 `FIA_MAX_AIC_CORE_NUM`（=26，注释写明"25 + 1 保证数组 8 字节对齐"）的数组，就是"**第 i 个核负责 B×N2 的哪一段、S1 的哪一段、S2 的哪一段**"的完整描述——这是 FAI 路径的分核契约。decode 走的 IFA 路径用的是 `incre_flash_attention` 自己的 `IncreFlashAttentionTilingDataV2`，语义相同（见 §3.3）。

其余 9 个子结构一句话概括：`BaseParams`（B/N2/G/S1/S2/D、`usedCoreNum`、`scaleValue`）、`MaskParams`（`attenMaskFlag`、`sparseMode`、`preToken`/`nextToken`）、`InnerSplitParams`（`mBaseSize`、`s2BaseSize` 内切块大小）、`WorkspaceParams`（`mm1ResSize` / `mm2ResSize` / `fdAccumOutSize` / `fdLogSumExpSize`）、`FlashDecodeParams`（FlashDecode 的规约分核，字段最多）、`PrefixParams` / `PseParams` / `LeftPaddingParams` / `PostQuantParams`（本文不展开）。

## 3. Host 侧：Tiling 设计

### 3.1 算子定义与形状推导

`def.cpp` 里 `key` / `value` 的 `ParamType` 是 `DYNAMIC` 而不是 `REQUIRED`——这允许它们以 tensorlist 形式传入（非连续场景，每个 batch 一个 tensor）。走 PagedAttention 时它们是单个 4 维 tensor，`input_layout` 对 K/V 失效（接口文档："在该场景下key、value的inputLayout参数无效"）。

输出 shape 推导在 `infershape.cpp`，规则是"其余维度与 query 一致，D 维与 value 一致"：

```cpp
// attention/fused_infer_attention_score/op_host/fused_infer_attention_score_infershape.cpp:233
} else if (attentionOutLayout == "BNSD") {
    attentionOutShape->SetDimNum(FIA_LAYOUT_DIM_NUMS_4);
    GetQueryBSND(queryShape, queryLayout, numHeadsPtr, b, s1, n1, d1);
    int64_t outD = valueD;
    outD = (outD == 0 || d1 == 0) ? d1 : outD;      // value 的 D 为 0 时退回 query 的 D
    *attentionOutShape = {b, n1, s1, outD};
}
```

对本例的 decode 输入 `query [1, 32, 1, 128]`（BNSD），输出就是 `[1, 32, 1, 128]`。

### 3.2 Tiling 路由表：触发条件 → 路径 → 实现类

`TilingFusedInferAttentionScore` 是整个算子的"交警"。它先读出关键轴和 `isPageAttention`，再按顺序问三个问题：

```cpp
// attention/fused_infer_attention_score/op_host/fused_infer_attention_score_tiling.cpp:2108
bool isPageAttention = context->GetOptionalInputShape(BLOCK_TABLE_INDEX) != nullptr ? true : false;
// ... 省略 GetB / GetQueryN / GetQueryS / GetValueD / CheckInputLayout / CheckOutShape ...
// attention/fused_infer_attention_score/op_host/fused_infer_attention_score_tiling.cpp:2127
bool usingIFA = IsUsingIFA(*context, inputLayoutStr, queryD, queryS);
bool usingFAI = IsUsingFAI(*context, inputLayoutStr, queryD);
if (usingFAI) {
    OP_CHECK_IF(TilingProcess4SplitFuse(context) != ge::GRAPH_SUCCESS, /* ... */, return ge::GRAPH_FAILED);
} else if (usingIFA) { // IFA tiling process
    OP_CHECK_IF(TilingProcess4IFA(context) != ge::GRAPH_SUCCESS, /* ... */, return ge::GRAPH_FAILED);
} else { // PFA tiling process
    OP_CHECK_IF(TilingProcess4PFA(context, static_cast<uint32_t>(queryD), b, queryS, queryN) != ge::GRAPH_SUCCESS,
        /* ... */, return ge::GRAPH_FAILED);
}
```

**`block_table` 存在与否就是 PagedAttention 的开关**，不靠任何属性。三条路径的判定条件和本文两个例子落在哪里：

| 路径 | 判定函数 | 触发条件（摘要） | tiling 实现 | kernel 入口 | tiling key 区间 | decode 例 | prefill 例 |
|---|---|---|---|---|---|---|---|
| FAI（split-fuse） | `IsUsingFAI` | `inputLayout == "TND"`、非 MLA、sparseMode ∈ {0,3,4}、D ≤ 256 且 Q/K/V 的 D 相等 | `FAInferTiling`（`flash_attention_infer_tiling.h`） | `flash_attention_interface.cpp` | ≥ 5e18 | 否（非 TND） | 否（非 TND） |
| IFA（decode） | `IsUsingIFA` → `IsGqaIfa` | BSH/BNSD/BSND 等布局下 **`queryS == 1`**；或 TND 且 D=512；或 MLA / 滑窗等 | `IFATiling`（`incre_flash_attention_tiling.cpp`） | `incre_flash_attention_FIAS_arch32` | ≥ 1e17 | **是** | 否 |
| PFA（prefill） | 其余情况 | 不满足上两条 | `PromptFlashAttentionTiling` | `prompt_flash_attention_FIAS_arch32` | ≥ 1e18 | 否 | **是** |

`IsGqaIfa` 的核心只有一行判断：

```cpp
// attention/fused_infer_attention_score/op_host/fused_infer_attention_score_tiling.cpp:1552
bool IsGqaIfa(gert::TilingContext &context, const string inputLayoutStr, const int64_t queryS, const int64_t queryD)
{
    if (context.GetOptionalInputTensor(QUERY_ROPE_INDEX) != nullptr) {
        return false;
    }
    if ((inputLayoutStr == "TND_NTD") || (inputLayoutStr == "TND")) {
        if (queryD == 512) { // 512: qD need 512
            return true;
        }
    }
    else if ((inputLayoutStr == "BSH") || (inputLayoutStr == "BNSD") || (inputLayoutStr == "BSND") ||
            (inputLayoutStr == "BNSD_NBSD") || (inputLayoutStr == "BSND_NBSD") || (inputLayoutStr == "BSH_NBSD")) {
        if (queryS == 1) {
            return true;
        }
    }
    return false;
}
```

这就是"**为什么要分 prefill / decode 两套 tiling**"在代码层面的答案：$S_q = 1$ 时 Q 侧只有 $B \times N_2 = 32$ 行，训练注意力那套"把 S_q 切到核"的策略根本切不出几块；而 $S_{kv}$ 很长，必须换一套以 KV 为主的切法。两套 tiling 的差异见 §3.5。

### 3.3 用 decode 例算一遍 tiling

decode 例走 `TilingProcess4IFA` → `IFATiling::DoSubOpTiling`。按调用顺序，host 依次算出下面这些量，每一步都给出本例的数值。

**第一步：核数与分组。** `GetNpuInfo()` 从平台取 `aivNum_ = GetCoreNumAiv()`、`aicNum_ = GetCoreNumAic()`，并要求 AIV:AIC 只能是 1:1 或 1:2（`incre_flash_attention_tiling.cpp:130-143`）。非 310P、非 CubeView 模式下 `coreNum_ = aivNum_`（`SetCoreNum()`，第 97-115 行）。下文按 A2 典型配置 **AIV:AIC = 2:1、aivNum_ = 48** 计算（具体板卡的核数待确认，算法本身与核数无关）。分组数 $G = N_2 / N_1 = 32 / 8 = 4$，在 IFA tiling 里叫 `nNumOfQInOneGroup_`。

**第二步：要不要 FlashDecode？** `IsFlashDecode()` 里有一条针对 PagedAttention 的经验规则：

```cpp
// attention/incre_flash_attention/op_host/incre_flash_attention_tiling_check.cpp:1001
if (pageAttentionFlag_ && socVersion_ == IfaSocVersion::SOC_ASCEND_910B &&
    perfMode != IfaPerfMode::CUBE_VIEW_MM_MLA && maxActualseq_ <= 1024U) { // 1024, 经验值
    return false;
}
```

本例 `maxActualseq_ = 1024`，**不启用 FlashDecode**。即使序列更长，GQA 场景还要同时满足 `B × N1 ≤ 0.4 × coreNum`（= 19.2，本例 8 ≤ 19.2 ✓）和 `maxActualseq_ ≥ 2048` 才会切 KV（`CheckCoreOkFlag`，第 1021-1047 行）。所以 S_kv ≤ 1024 的 PA decode 一律走下面的"按 B×N1 分核"路径。

**第三步：S_kv 的内切块大小。** `CalcInnerSize(seqSize_)`：

```cpp
// attention/incre_flash_attention/op_host/incre_flash_attention_tiling.cpp:2606
sInnerSize_ = MAX_SPLIT_SIZE; // 8192
if (antiQuantFlag_) {
    // ... 省略伪量化分支 ...
} else {
    // GQA 场景下 nNumOfQInOneGroup_ 和 sInnerSize_ 直接影响 workspace 大小，
    // 这里根据 nNumOfQInOneGroup_ 将 sInnerSize_ 分为 8192、4096、2048 三档
    uint32_t sInnerSize[3U] = {8192U, 4096U, 2048U};
    uint32_t idx = std::min(nNumOfQInOneGroup_ / 5U, 2U);
    sInnerSize_ = sInnerSize[idx];
}
// ... 省略 rope / 310P 分支 ...
// PA 特性泛化场景，blockSize_ 可能为 112 等值，无法被 sInnerSize_ 整除时向下对齐到 blockSize 的倍数
if (pageAttentionFlag_ && blockSize_ != 0U) {
    if (sInnerSize_ % blockSize_ != 0U) {
        sInnerSize_ = (sInnerSize_ / blockSize_) * blockSize_;
    }
}
sInnerLoopTimes_ = (seqSize + sInnerSize_ - 1U) / sInnerSize_;   // S_kv 要循环几次
sInnerSizeTail_ = seqSize - (sInnerLoopTimes_ - 1U) * sInnerSize_;
if (sInnerSize_ > seqSize && (!(isWorkspace_ && splitKVFlag_))) {
    sInnerSize_ = seqSize;                                          // 块比序列还长：缩成序列长度
}
```

代入本例：`idx = min(4/5, 2) = 0` → `sInnerSize_ = 8192`；`8192 % 128 == 0` 不用下调；`sInnerLoopTimes_ = ceil(1024/8192) = 1`；最后 `sInnerSize_` 缩成 1024。**S_kv 在本例只循环 1 次**——一个内切块就装下了整个序列的 1024 个 token。

把序列拉长可以看到循环次数怎么变：S_kv = 16384 时 `ceil(16384/8192) = 2` 次；S_kv = 20480 时 `ceil(20480/8192) = 3` 次，尾块 `sInnerSizeTail_ = 20480 − 2×8192 = 4096`。这些数字直接对应 §4.3 里 kernel 的 `sInnerLoop` 循环。

**第四步：B×N2 怎么分核。** `SplitBN()` 先算任务总数 `bn`，再按任务数和核数的关系选分法：

```cpp
// attention/incre_flash_attention/op_host/incre_flash_attention_tiling.cpp:2353
ge::graphStatus IFATiling::SplitBN()
{
    uint32_t bn;
    if (inputLayout_ == IfaLayout::BSH_BSND || (gqaKvNZFlag_ && inputLayout_ == IfaLayout::TND)) {
        bn = batchSize_ * numKvHeads_ * s1Outer_;
    } else {
        bn = batchSize_ * numKvHeads_ * gOuter_;     // 本例：1 × 8 × 1 = 8
    }
    // ... 省略 ...
    if (actualLenDims_ == 1U || bn <= coreNum_ || /* ... */) {
        return SplitBN_V0();                          // 任务数 ≤ 核数：一核一个任务
    }
    // ... 省略：任务数 > 核数时按 actualSeqLengths 负载均衡分核 ...
}
```

注意这里的 `bn` 用的是 **`numKvHeads_`（N1=8）而不是 `numHeads_`（N2=32）**——这就是 GQA 在 tiling 里的体现：一组 4 个 Q 头共享同一份 K/V，所以以 KV 头为调度单位，K/V 只搬一次。`gOuter_` 对非 MLA 场景默认为 1（第 407 行）。本例 `bn = 8 ≤ coreNum_ = 48`，走 `SplitBN_V0()`，用的是系列第 01 篇讲过的 former / tail 模式：

```cpp
// attention/incre_flash_attention/op_host/incre_flash_attention_tiling.cpp:2537
formerCoreNum_ = bn % coreNum_;                 // 8 % 48 = 8
if (formerCoreNum_ == 0U) {
    blockSplitBn2Range_ = bn / coreNum_;
    tailSplitedBatchRange_ = blockSplitBn2Range_;
} else {
    blockSplitBn2Range_ = bn / coreNum_ + 1U;  // 0 + 1 = 1：前 8 个核每个 1 个任务
    tailSplitedBatchRange_ = blockSplitBn2Range_ - 1U;
}
usedCoreNum_ = bn > coreNum_ ? coreNum_ : bn;  // 8
for (uint32_t i = 0U; i < formerCoreNum_; i++) {
    startIdxEachCore_[i] = blockSplitBn2Range_ * i;   // 第 i 个核从第 i 个任务开始
}
```

**结果：只用 8 个调度单位（`usedCoreNum_ = 8`），每个负责 1 个 KV 头及其对应的 4 个 Q 头。** 在 AIV:AIC = 2:1 的配置下，这 8 个单位对应 8 个 Cube 核加 16 个向量核；48 个向量核里仍有 32 个闲置，这是 decode 并行度不足的根源，也是 FlashDecode 存在的理由（§5）。

最后 `CalcNumBlocks()` 用 `aivNum = cvRatio_ × usedCoreNum_ = 16`、`aicNum = usedCoreNum_ = 8` 调 `CalcTschBlockDim(aivNum, aicNum, aivNum)` 得到 BlockDim（第 3473 行起；精确值待确认）。

把上面四步汇成一张表：

| Tiling 量 | 代码字段 | 本例算式 | 结果 |
|---|---|---|---|
| 分组数 | `nNumOfQInOneGroup_` | 32 / 8 | 4 |
| 可用向量核 | `coreNum_` = `aivNum_` | 平台 `GetCoreNumAiv()`（A2 典型 48，待确认） | 48 |
| FlashDecode | `splitKVFlag_` | PA 且 S_kv ≤ 1024 → false | 关闭 |
| S_kv 内切块 | `sInnerSize_` | min(8192, S_kv)，按 128 对齐 | 1024 |
| S_kv 循环次数 | `sInnerLoopTimes_` | ceil(1024 / 8192) | **1** |
| 任务总数 | `bn` | B × N1 × gOuter = 1 × 8 × 1 | 8 |
| 实际用核 | `usedCoreNum_` | min(8, 48) | **8** |
| 每核任务 | `blockSplitBn2Range_` | 1 | 1 个 KV 头 = 4 个 Q 头 |
| 每核读 K | — | 1024 × 128 × 2 B | 256 KB |
| 每核读 V | — | 同上 | 256 KB |
| 每核读 Q | — | 4 × 1 × 128 × 2 B | 1 KB |
| 每核写 O | — | 4 × 1 × 128 × 2 B | 1 KB |

### 3.4 workspace 大小

IFA 的 workspace 由 `IFATiling::CalcWorkSpace()`（`incre_flash_attention_tiling.cpp:2805`）计算，起点是 `libapiSize_`（平台 `GetLibApiWorkSpaceSize()`），然后累加四类用途：

1. **Cube/Vector 的中间结果**：`CalcWorkSpaceForBmmAll()` 为每个活动核预留 MM1 结果（`mmResUbSize_`）、softmax 结果、MM2 结果（`bmm2ResUbSize_`）等。这两个尺寸由 `CalcUbBmm()` 给出：`mmResUbSize_ = msdIterNum_ × sInnerSizeAlign_ × cubeMSize`，其中 `cubeMSize = nNumOfQInOneGroup_ × qSeqSize_ = 4`，本例 = 1024 × 4 = 4096 个元素；`bmm2ResUbSize_ = headDimAlign_ × 4 = 512` 个元素。
2. **FlashDecode 规约区**：`NormalCalcFDWorkSpace()` 在 `splitKVFlag_` 为真时预留 `accumOutSize + logSumExpSize`——每个任务块各一份部分和与 (logsumexp)。本例 FD 关闭，这部分为 0。
3. **PagedAttention 回调信息**：每个活动核 64 B × 2 份（MM1、MM2 各一份，"matmul 回调信息需要 7 个 uint32 值，dcci cacheline 需要 64B 对齐"）。本例 = 8 × 64 × 2 = **1 KB**。
4. **系统前缀等可选特性**：`isSysPrefixTiling_` 为真时追加 rowMax/rowSum 等，本例为 0。

所以 workspace 的语义是"**Cube 与 Vector 之间不经过 UB 的交接区 + 多核规约的暂存区**"，而不是输入输出的副本。总大小依赖 `libapiSize_` 和 matmul tiling 的结果，本例的精确字节数待确认；上面第 3 项 1 KB 是可以手算的部分。

### 3.5 prefill 例的 tiling 差异

prefill 例（$S_q$ = 1024）不满足 `IsGqaIfa`（要求 `queryS == 1`）也不满足 `IsUsingFAI`（要求 TND），落到 `TilingProcess4PFA`：

```cpp
// attention/fused_infer_attention_score/op_host/fused_infer_attention_score_tiling.cpp:918
uint64_t tilingKey = 7U;
uint32_t blockDimToBeSet;
pfa_tiling.fromPFA_ = false;
ret = pfa_tiling.RunBigKernelTilingWithParams(contextParamsForPFATiling, tilingKey, blockDimToBeSet, pfaTilingData);
tilingKey += BENCHMARK_TILING_KEY;                 // 1e18
context->SetTilingKey(tilingKey);                  // 1000000000000000007
context->SetBlockDim(blockDimToBeSet);
pfaTiling.PromptFlashAttentionSetTilingData(context, pfaTilingData);
```

PFA 的 TilingData 是另一套 `PromptFlashAttentionTilingData`，分核的核心字段是 `s1OuterSize` / `s2OuterSize`（`prompt_flash_attention_tiling.cpp:4854-4863`）：

```cpp
auto &coreParams = mlaTilingData.PFAcoreParams;
coreParams.set_s1BaseSize(s1BasicBlock);
coreParams.set_s1BaseTailSize(CalcTailSize(s1Size, s1BasicBlock));
coreParams.set_s1OuterSize(CeilDivision(s1Size, s1BasicBlock));     // S_q 被切成几段
coreParams.set_s2BaseSize(s2BasicBlock);
coreParams.set_s2BaseTailSize(CalcTailSize(s2Size, s2BasicBlock));
coreParams.set_s2OuterSize(CeilDivision(s2Size, s2BasicBlock));     // S_kv 被切成几段
nRatio = std::min(nRatio, coreParams.get_s2OuterSize());
coreParams.set_s2OuterSize(CeilDivision(coreParams.get_s2OuterSize(), nRatio));
coreParams.set_nRatio(nRatio);
```

两个例子的对照（prefill 的 `s1BasicBlock` / `s2BasicBlock` 具体取值由 PFA tiling 内部按 UB 容量计算，本文未展开，标为待确认；下面的差异是结构性的）：

| 维度 | decode 例（IFA） | prefill 例（PFA） |
|---|---|---|
| Q 行数 | B × N2 × S_q = 32 | B × N2 × S_q = 32,768 |
| 调度单位 | (b, **kv 头**)，共 8 个任务，GQA 共享 K/V | (b, **q 头**, S_q 段)，S_q 可切成 `s1OuterSize` 段 |
| 可切到核的维度 | 只有 B×N1；S_kv 在核内循环 | S_q 与 S_kv 都可外切（`s1OuterSize`、`s2OuterSize`） |
| 本例并行度 | 8 个任务 → 8 个核 | 32 个 (b, n2) × s1OuterSize 段 → 可填满所有核 |
| S_kv 内切块 | `sInnerSize_` = 1024（受 8192/4096/2048 三档和 blockSize 对齐约束） | `s2BaseSize`（UB 驱动，待确认） |
| TilingData | `IncreFlashAttentionTilingDataV2`（IFA） | `PromptFlashAttentionTilingData`（PFA） |
| tiling key | `GenTilingKey()`，paVal 位标记 PA | 1000000000000000007 |
| 每核读 K/V | 256 KB + 256 KB（一个 KV 头） | 按 `s2BaseSize` 分块，每块 × 128 × 2 B |
| 瓶颈 | 搬数（memory-bound） | 计算与搬数并重，更接近训练 FlashAttention |

一句话：**prefill 把 Q 的 S 维当成分核的主要来源，decode 没有 S_q 可切，只能靠 B×N1 和 S_kv 的切分。**

## 4. Device 侧：Kernel 设计

### 4.1 kernel 入口与按 key 分发

入口函数 `fused_infer_attention_score` 的签名有 32 个 `__gm__ uint8_t*` 参数，与 def.cpp 的输入一一对应，`blocktable` 是第 14 个（下标 `BLOCK_TABLE_INDEX = 14`）。入口本身不含计算，只按 §2.2 的三个 key 区间分发；FAI 区间（≥ 5e18）内部再用精确 key 选择上百个模板（`QF16_KVF16_OUTF16_NOLSEOUT_TND_PAGEDCACHE_CAUSALMASK_SPLITFUSE_TILING` 这类命名里，`PAGEDCACHE` 与否就是 `PAGED_CACHE_FLAG` 模板参数）。本节的代表性 kernel 选 FAI 路径的 `flash_attention_regular_decode.h`——它是最"干净"的 decode 实现，PagedAttention 的 gather 逻辑在里面一目了然；IFA 路径的 kernel 结构相同但分支更多。

### 4.2 数据流

```mermaid
flowchart LR
    subgraph GM["GM"]
        Q["query: 1 x 32 x 1 x 128, 8 KB"]
        KC["key cache: BlockNum x 128 x 8 x 128"]
        VC["value cache: BlockNum x 128 x 8 x 128"]
        BT["block_table: 1 x 8, INT32"]
        SKV["actualSeqLengthsKv: 1024"]
        WS["workspace: S / P / OTmp / FD 规约区"]
        O["attentionOut: 1 x 32 x 1 x 128, 8 KB"]
    end
    subgraph CORE["每个核 (本例 8 个核, 每核 1 个 KV 头)"]
        direction TB
        T0["读 taskIdx: curBatch, kvNBlockIdx"]
        T1["kvSeqlen = actualKvseqlen[curBatch]，kvSLoopNumTotal = ceil(kvSeqlen, blockSize) = 8"]
        T2["getKVOffset: kOffset = blockTable[i] x blockSize x strideKV"]
        L1["L1: Q 4 行 + K 块 (最多 MAX_KV_STACK_LEN=512 行)"]
        MM1["Cube MM1: S = Q x K^T, 4 x 512"]
        V1["Vector: online softmax (scale, max, exp, sum) 得到 P"]
        L1B["L1: V 块"]
        MM2["Cube MM2: O += P x V"]
        T3["下一个 block_stack (步进 MAX_KV_STACK_LEN/blockSize = 4 个 block)"]
        T2 --> T3
        T3 --> MM1
    end
    Q --> L1
    BT --> T2
    SKV --> T1
    KC --> L1
    VC --> L1B
    MM1 --> WS
    WS --> V1
    V1 --> WS
    WS --> MM2
    MM2 --> O
```

decode 的单核数据流是一个 **"按 KV block 堆叠的外循环 + QK^T / softmax / PV 的三段流水"**：Q 只有 4 行，第一次进 L1 后就不再搬；K、V 按 block 依次进 L1；每次 MM1 的结果写到 workspace，Vector 核读 workspace 做 online softmax，再写回 workspace 供 MM2 用。Q 与 K/V 的读比是 1 KB : 512 KB，**KV 的搬运效率几乎就是整个 kernel 的效率**。

### 4.3 核心计算步骤

**第一步：从 tiling 取参数、绑定全局内存。** `FAInferKernelDecoding::operator()` 开头把 TilingData 里的 `blockSize`、`maxNumBlocksPerBatch`、`kvHeads` 等读到寄存器，并把 workspace 切成 `gS`（MM1 结果）、`gP`（softmax 结果）、`gOTmp` / `gOUpdate`（输出累加）四段（`flash_attention_regular_decode.h:74-128`）。其中 `gBlockTable` 的类型是 `GlobalTensor<int32_t>`，与 def.cpp 的 `DT_INT32` 一致。

**第二步：算出这条序列有多少个 KV block、一次堆叠几个。**

```cpp
// attention/fused_infer_attention_score/op_kernel/flash_attention_regular_decode.h:257
uint32_t noSkipKvS = kvSeqlen;                                        // 本例 1024
uint32_t kvSLoopNumTotal = NpuArch::Detail::Alignment::CeilDiv(noSkipKvS, pagedBlockSize);   // ceil(1024/128) = 8

uint32_t blockStackNum = MAX_KV_STACK_LEN / pagedBlockSize;           // 512 / 128 = 4：一次搬 4 个 block
uint32_t stackSeqTile;
uint32_t stackSeqTilePad = blockStackNum * pagedBlockSize;            // 512 行
uint32_t preKVNum = PRE_LAUNCH * blockStackNum;                       // 2 × 4：预取 2 轮
int32_t stackSeqCount = 0;
// ...
for (uint32_t kvSIdx = 0; kvSIdx < kvSLoopNumTotal + preKVNum; kvSIdx += blockStackNum) {
    if (kvSIdx < kvSLoopNumTotal) {
        if (kvSIdx + blockStackNum > kvSLoopNumTotal - 1U) {
            stackSeqTile = noSkipKvS - kvSIdx * pagedBlockSize;       // 尾块：实际行数
        } else {
            stackSeqTile = pagedBlockSize * blockStackNum;            // 整块：512 行
        }
```

`MAX_KV_STACK_LEN = 512`、`PRE_LAUNCH = 2`、`Q_TILE_CEIL = 128` 是 `kernel_common.hpp:44-51` 的常量。本例 8 个 block、每次堆 4 个，外循环 `kvSIdx = 0, 4` 共 **2 轮**（再加 2 轮预取收尾），每轮 MM1 的形状是 `rowNum × stackSeqTile = 4 × 512`。注意这个"512 行一堆"的粒度比 host 侧 `sInnerSize_ = 1024` 更细：host 的内切块决定 workspace 的大小，kernel 内部再按 L1 容量拆成 512 行的小块。

**第三步：PagedAttention 的地址翻译——非线性内存如何变成连续 KV。** 这是本算子最核心的一行代码：

```cpp
// attention/fused_infer_attention_score/op_kernel/attn_infra/gemm/block/block_mmad_qk.hpp:175
__aicore__ inline
void getKVOffset(AscendC::GlobalTensor<int32_t> &gBlockTable, uint32_t &kOffset, uint32_t nowNIdx,
     uint32_t startOffset, uint32_t strideKV, uint32_t blockSize)
{
    uint32_t blockTableId = gBlockTable.GetValue(nowNIdx);              // 第 nowNIdx 个逻辑块在哪个物理块
    kOffset = blockTableId * blockSize * strideKV + startOffset * strideKV;   // 物理块起点 + 块内偏移
}

__aicore__ inline
void resetBlockStart(uint32_t kvStart, uint32_t pagedBlockSize)
{
    blockStartOffset = kvStart * maxKVStackLen % pagedBlockSize;   // 本轮从块内第几行开始
}

__aicore__ inline
void updateBlockOffset(uint32_t nowLen, uint32_t &curBlockIdx, uint32_t blockSize){
    if(blockStartOffset + nowLen == blockSize){                      // 这个块读满了，换下一个逻辑块
        blockStartOffset = 0;
        curBlockIdx++;
    } else{
        blockStartOffset += nowLen;
    }
}
```

`strideKV = kvHeads × embed = 8 × 128` 是 BnNBsD 布局下一个 token 的 K 在 GM 里的行跨度。于是第 `nowNIdx` 个逻辑块的第 `startOffset` 个 token 的地址 = `block_table[nowNIdx] × 128 × 1024 + startOffset × 1024`（元素数）。`blockMmadQK` 的调用方把 `gBlockTable[blockBOffset]`（`blockBOffset = curBatch × maxNumBlocksPerBatch`，即本 batch 在表中的起点）传进来，搬运循环里 `getKVOffset` / `updateBlockOffset` 交替推进，**把 8 个散落在任意物理位置的 block 逐块搬进 L1，拼成逻辑上连续的 K**。这里没有"先 gather 到一段连续 GM 再算"的中间步骤——地址翻译直接融进了 MM1 的搬运指令里。

**第四步：MM1、online softmax、MM2。** Cube 侧 `blockMmadQK(gQ[...], gK[...], gS[...], gBlockTable[blockBOffset], ...)` 算 $S = QK^\top$，结果写 workspace；Vector 侧 `epilogueOnlineSoftmax(gP, gS, ...)` 做 online softmax（第 334 行，`(stackSeqCount == 0)` 作为"是否第一块"的标志决定要不要初始化 max/sum）；然后 `blockMmadPV` 算 $O \mathrel{+}= P V$。这三步与训练 FlashAttention 的分块 online softmax 相同，区别只在 M 维从 128 行变成了 4 行。

### 4.4 用 decode 例走一遍单个核的执行

以第 3 个核（`coreIdx = 3`）为例，它分到 `taskIdx = 3`：`curBatch = 3 / 8 = 0`，`kvNBlockIdx = 3`，即第 0 个 batch 的第 3 个 KV 头（对应 Q 头 12~15）。

| 步骤 | 读 / 写 | 算式 | 字节 |
|---|---|---|---|
| 读 Q（只读一次） | GM → L1 | 4 头 × 1 行 × 128 × 2 B | 1 KB |
| 读 block_table | GM → 寄存器 | 8 × 4 B | 32 B |
| 第 1 轮（block 0~3）读 K | GM → L1 | 512 行 × 128 × 2 B | 128 KB |
| 第 1 轮 MM1 | Cube | 4 × 512 × 128 × 2 = 0.52 MFLOP | — |
| 第 1 轮 S → workspace | L0C → GM | 4 × 512 × 4 B | 8 KB |
| 第 1 轮 softmax → P | Vector，GM ↔ UB | 4 × 512 × (4 + 2) B | 12 KB |
| 第 1 轮读 V | GM → L1 | 512 行 × 128 × 2 B | 128 KB |
| 第 1 轮 MM2 | Cube | 4 × 128 × 512 × 2 = 0.52 MFLOP | — |
| 第 2 轮（block 4~7） | 同上 | 128 KB K + 128 KB V + 1.05 MFLOP | — |
| 写 O | GM | 4 × 128 × 2 B | 1 KB |
| **单核合计** | | K 256 KB + V 256 KB = 512 KB，计算 2.1 MFLOP | **512 KB 搬运** |

8 个核合计：搬 4 MB（K 2 MB + V 2 MB，每核 512 KB），算 8 × 2.1 = 16.8 MFLOP，与 §1.3 的总量一致。每个核 2 轮外循环、每轮 1 次 MM1 + 1 次 softmax + 1 次 MM2。

### 4.5 内存管理与 UB 容量验证

decode kernel 的 UB 主要被 Vector 侧的 softmax 占用，Cube 侧的 Q/K/V 走 L1（`L1_MAX_SIZE = 524288` = 512 KB）。host 侧 `CalcUbBmm()` 给出的、与 UB 分块相关的尺寸如下（元素数，fp32 按 4 B、fp16 按 2 B）：

| 缓冲区 | 代码字段 | 本例算式 | 元素数 | fp32 字节 |
|---|---|---|---|---|
| MM1 结果块 | `mmResUbSize_` | `sInnerSizeAlign_` × `cubeMSize` = 1024 × 4 | 4096 | 16 KB |
| MM2 结果块 | `bmm2ResUbSize_` | `headDimAlign_` × 4 = 128 × 4 | 512 | 2 KB |
| softmax 临时区 | `softmaxFlashTmpSize_` | `GetSoftMaxFlashV2MinTmpSize([4, 1024])` | 库函数返回，待确认 | — |
| mask 临时区 | `selectWithByteMaskTmpMinSize_` | 无 mask 时为 0 | 0 | 0 |
| Q 预处理 | `qPreSizeMla_` | MLA 场景，本例不用 | — | — |

能确定的两个块合计 18 KB，远小于 A2 的 192 KB UB；其余 softmax 临时区由 Ascend C 库函数按 shape 计算，精确的 UB 占用待确认。decode 的 UB 压力本来就小（M 只有 4 行），真正紧张的是 L1：K、V 各最多 512 行 × 128 × 2 B = 128 KB，双缓冲后 256 KB × 2 = 512 KB 刚好是 `L1_MAX_SIZE`，这也是 `MAX_KV_STACK_LEN = 512` 的来源（第 156-159 行用 `L1_MAX_SIZE - embedV × MAX_KV_STACK_LEN × sizeof(ElementV)` 反推 QK 可用的 L1 空间）。

## 5. 性能设计

**并行策略：以 KV 头为调度单位。** GQA 下 4 个 Q 头共享一份 K/V，`SplitBN` 按 `numKvHeads_` 而不是 `numHeads_` 分核，K/V 的读取量直接除以 4。代价是任务数变少：B=1 时只有 8 个任务，48 个向量核大部分空闲。这就是 decode 的根本矛盾——**省带宽和用满核数互相打架**。

**FlashDecode：把 S_kv 切到多核再规约。** 当 B×N1 填不满核、而 S_kv 足够长时，`IsFlashDecode()` 返回 true，走 `SplitBNS()`：每个 (b, kv 头) 的 S_kv 被切成若干段分给不同核，各核算出部分和与部分 logsumexp 写到 workspace 的 `fdAccumOutSize` / `fdLogSumExpSize` 区，再由一个规约 kernel 合并。TilingData 里的 `FusedInferAttentionFlashDecodeParams`（`numOfFdHead`、`s2SplitNumOfFdHead`、`s2SplitStartIdxOfCore` 等十几个数组）就是为这个场景准备的。触发条件是经验值：非 GQA 要求 `B×N1 ≤ 0.5 × coreNum`，GQA 还要 `maxActualseq_ ≥ 2048`，且 PA 在 910B 上 S_kv ≤ 1024 时直接关闭（§3.3 第二步）。本文的 decode 例（S_kv=1024）不触发；S_kv 拉到 4096 时，`B×N1 = 8 ≤ 0.4×48` 且 `4096 ≥ 2048` 两个条件都满足，就会切 KV。

**KV 分块与 L1 容量对齐。** `MAX_KV_STACK_LEN = 512` 让 K、V 各占 128 KB，双缓冲正好填满 512 KB L1；`blockStackNum = 512 / blockSize` 把物理 block 整数个地堆叠，避免一个 block 被拆到两轮。`CalcInnerSize` 里"PA 场景 `sInnerSize_` 向下对齐到 blockSize 的倍数"也是同一个目的——注释写得很直白："blockSize 可能为 112 等值，无法被 sInnerSize 整除，当 step×base 跨 block 时，搬运处理复杂"。

**预取。** `PRE_LAUNCH = 2` 让外循环多跑 2 轮，提前把后面 2 轮的 K/V 发出去，用 MTE2 的延迟掩盖 Cube 的等待。`getKVOffset` 的地址翻译在发射搬运指令前完成，不占流水线。

**Cube-Vector 协同。** kernel 以 `KERNEL_TYPE_MIX_AIC_1_2` 启动（入口第 55 行），一个 Cube 核配两个 Vector 核；Cube 侧用 `SetFlag<HardEvent::M_MTE1>` 等八个事件 ID 管理流水，Vector 侧用 `MTE3_V` / `V_MTE2` 等事件同步（第 134-194 行）。MM1 的结果经 workspace 交给 Vector 做 softmax，再经 workspace 交回 Cube 做 MM2——两次交接都走 GM 而不是 UB，这是 FAI 架构"split-fuse"（Cube 与 Vector 分离、用 workspace 衔接）的由来。

**PagedAttention 的代价与收益。** 接口文档说得很坦率："通常情况下，PagedAttention 可以提高吞吐量，但会带来性能上的下降"。收益是显存：按 block 分配、按需增长，不再为最大序列长度预留连续显存，batch 间可以共享 block 池；代价是 K/V 在 GM 里不连续，每个 block 的搬运都要查一次 `block_table`，且 `block_size` 越小碎片越多。文档因此建议优先用 BnNBsD 布局（`kv cache 排布为 BnNBsD 时性能通常优于 BnBsH`），并且 `blockSize` 需按 D 对齐（GQA 且 D=64/128 时 16 对齐、最大 1024）。

## 6. 调用与测试

### 6.1 aclnn 两段式接口

V4 接口的 `GetWorkspaceSize` 有 38 个参数，这里只列与本文相关的骨架（完整签名见 `docs/aclnnFusedInferAttentionScoreV4.md`）：

```cpp
aclnnStatus aclnnFusedInferAttentionScoreV4GetWorkspaceSize(
    const aclTensor     *query,                       // [B, N2, S_q, D]（BNSD）
    const aclTensorList *key,                         // PA 时: 单 tensor [BlockNum, blockSize, N1, D]
    const aclTensorList *value,                       // 与 key 同 shape
    const aclTensor     *pseShiftOptional,
    const aclTensor     *attenMaskOptional,
    const aclIntArray   *actualSeqLengthsOptional,    // Q 的有效长度 [B]
    const aclIntArray   *actualSeqLengthsKvOptional,  // KV 的有效长度 [B]，PA 场景必须传
    /* ... 省略 6 个量化 scale/offset 参数 ... */
    const aclTensor     *antiquantScaleOptional,
    const aclTensor     *antiquantOffsetOptional,
    const aclTensor     *blockTableOptional,          // [B, maxBlockNumPerSeq]，INT32，PA 的开关
    /* ... 省略 padding / 分离反量化 / 共享前缀 / rope / sink 参数 ... */
    int64_t              numHeads,                    // = N2 = 32
    double               scaleValue,                  // 1/sqrt(D)
    int64_t              preTokens,
    int64_t              nextTokens,
    char                *inputLayout,                 // "BNSD"
    int64_t              numKeyValueHeads,            // = N1 = 8，须整除 numHeads
    int64_t              sparseMode,                  // 见下表
    int64_t              innerPrecise,
    int64_t              blockSize,                   // PA 时非 0，本例 128
    /* ... 省略 antiquantMode / softmaxLseFlag / keyAntiquantMode / valueAntiquantMode / queryQuantMode ... */
    const aclTensor     *attentionOut,
    const aclTensor     *softmaxLse,
    uint64_t            *workspaceSize,
    aclOpExecutor      **executor);
```

decode 例的调用要点：`query` 形状 `[1, 32, 1, 128]`；`key`/`value` 为 `[8, 128, 8, 128]` 的单元素 tensorlist（或者更大的 block 池）；`blockTableOptional` 为 `[1, 8]` 的 INT32，内容是 8 个物理块号；`actualSeqLengthsKvOptional = [1024]`；`numHeads = 32`、`numKeyValueHeads = 8`、`blockSize = 128`、`inputLayout = "BNSD"`。

`examples/test_aclnn_fused_infer_attention_score.cpp` 的调用骨架与第 01 篇一致（初始化 → 创建 aclTensor → `GetWorkspaceSize` → `aclrtMalloc` → 执行 → 同步 → 比对），示例里 `blockSize` 初始化为 0（第 181 行），即默认不走 PA。

### 6.2 支持的 attention mask 类型

`sparseMode` 的取值来自接口文档的 Mask 表（`docs/aclnnFusedInferAttentionScoreV4.md:913-955`）：

| sparseMode | 含义 | 对 attenMask 的要求 |
|---|---|---|
| 0 | defaultMask：不传 mask 则不做 mask，忽略 preTokens/nextTokens；传了则需要完整矩阵，表示 preTokens 与 nextTokens 之间的部分需要计算 | 可选，完整矩阵 |
| 1 | allMask | 必须传入完整 attenmask |
| 2 | leftUpCausal（左上角为顶点的下三角） | 传入优化后的下三角矩阵，对角线全 0 |
| 3 | rightDownCausal（右上角为顶点的下三角） | 同上 |
| 4 | band | 同上，需 preTokens/nextTokens |
| 5 / 6 / 7 / 8 | prefix / global / dilated / block_local | **不支持** |

decode 例的 Q_S=1、QK_D=V_D、不传 rope 时，接口文档明确 `preTokens`、`nextTokens`、`sparseMode` "该参数无效"——单个 token 对所有历史 token 做注意力，没有 mask 可言。mask 只在 prefill 例（Q_S=1024）里有意义，通常用 `sparseMode = 2` 的 causal mask。

### 6.3 UT 的组织方式

`tests/ut/op_host/` 下有 `test_fused_infer_attention_score_infershape.cpp`（708 行，输出 shape / dtype）和 `arch35/test_fused_infer_attention_score_tiling.cpp`（13,711 行，Ascend 950 的 tiling 用例）；A2/A3 的 tiling 用例复用 `incre_flash_attention` / `prompt_flash_attention` 各自的 UT。这与 §2.1 的"复用子算子实现"是一致的——**融合算子的 host 侧只测试自己的路由和参数转换，子算子的 tiling 由子算子的 UT 覆盖**。

## 7. 面试与工作中怎么讲这个算子

**Q1：推理注意力和训练 FlashAttention 的本质差别是什么？**
三点：KV 的来源（Cache 而非现算）、S_kv 随生成步增长、decode 时 Q 只有 1 行。后果是瓶颈从 Cube 变成 MTE2：本文的例子每步读 4 MB 只算 16.8 MFLOP。工程上体现为 tiling 必须分两套——`IsGqaIfa` 用 `queryS == 1` 把 decode 路由到 IFA tiling，以 KV 头为调度单位、在核内循环 S_kv；prefill 走 PFA tiling，可以把 S_q 切到核。

**Q2：KV Cache 的分页存储是怎么工作的？kernel 怎么读不连续的 KV？**
三个参数：`block_table`（[B, maxBlockNumPerSeq] 的 INT32，逻辑块到物理块的映射）、`block_size`（每个 block 的 token 数）、`actual_seq_lengths_kv`（每个 batch 的有效长度）。K/V 张量是 `[BlockNum, blockSize, N1, D]`。kernel 里 `getKVOffset` 做 `kOffset = blockTable[i] × blockSize × strideKV + startOffset × strideKV`，地址翻译融在 MM1/MM2 的搬运里，不需要先 gather 成连续 tensor。本例 8 个 block、每 block 256 KB K + 256 KB V。

**Q3：什么是 GQA，算子里怎么体现？**
`num_key_value_heads`（N1）整除 `num_heads`（N2），一组 N2/N1 个 Q 头共享一份 K/V。tiling 里 `bn = B × numKvHeads_ × gOuter`，按 KV 头分核；kernel 里 `groupSize = qHeads / kvHeads`，MM1 的 M 维是 groupSize × qSeqlen = 4。本例 K/V 读取量比 MHA 少 4 倍。

**Q4：decode 时 B=1 只有 8 个任务，48 个核用不满怎么办？**
这是 FlashDecode 解决的问题：`IsFlashDecode()` 在 B×N1 远小于核数且 S_kv 足够长时返回 true，把每个头的 S_kv 切成多段分给不同核，各核写部分结果到 workspace，再规约合并。触发条件是经验值（GQA 要求 S_kv ≥ 2048 且 B×N1 ≤ 0.4×核数；PA 在 910B 上 S_kv ≤ 1024 直接关闭）。另一个方向是增大 batch——PagedAttention 的 block 池正是为了让多个请求的 KV 共享显存、提高解码 batch。

**Q5：PagedAttention 和 `gather_pa_kv_cache` 是什么关系？**
`gather_pa_kv_cache` 是独立的 gather 算子：按 `blockTables` 的 blockId 和 `seqLens` 把不连续的 token 搬运、拼接成连续的 `keyRef`/`valueRef`（README 原文）。它适合需要**显式**连续 KV 的场景（比如走不支持 PA 的老算子）。`fused_infer_attention_score` 传了 `block_table` 后，把同样的地址翻译直接融进注意力 kernel 的 MM1/MM2 搬运里，省掉一次 GM 读写——这也是它比"先 gather 再 attention"两步调用更快的原因。

## 8. 参考资料

- 仓库与文档：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md)
- 本算子：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/fused_infer_attention_score/README.md) · [aclnn V4 接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/fused_infer_attention_score/docs/aclnnFusedInferAttentionScoreV4.md) · [tiling 入口](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/fused_infer_attention_score/op_host/fused_infer_attention_score_tiling.cpp) · [TilingData](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/fused_infer_attention_score/op_host/fused_infer_attention_score_tiling.h) · [kernel 入口](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/fused_infer_attention_score/op_kernel/fused_infer_attention_score.cpp) · [decode kernel](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/fused_infer_attention_score/op_kernel/flash_attention_regular_decode.h) · [MM1 分块与 PA 地址翻译](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/fused_infer_attention_score/op_kernel/attn_infra/gemm/block/block_mmad_qk.hpp)
- 复用的子算子：[incre_flash_attention tiling](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/incre_flash_attention/op_host/incre_flash_attention_tiling.cpp) · [incre_flash_attention tiling check](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/incre_flash_attention/op_host/incre_flash_attention_tiling_check.cpp) · [prompt_flash_attention tiling](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/prompt_flash_attention/op_host/prompt_flash_attention_tiling.cpp)
- 相关算子：[gather_pa_kv_cache README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/gather_pa_kv_cache/README.md)
- 论文：[Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180) · [FlashDecoding](https://github.com/Dao-AILab/flash-attention/blob/main/README.md#flashdecoding) · [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- Ascend C 文档：[《Ascend C 算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)（重点看 Cube 与 Vector 的分工、L1/UB 容量、MIX_AIC_1_2 核类型）

<!-- 事实核对记录
以下断言均在仓库 /home/z00802863/ops-transformer（9.0.0, a138580d）中用 grep 回查：
1. block_table 输入存在且为 INT32 / OPTIONAL：op_host/fused_infer_attention_score_def.cpp:281-285 `this->Input("block_table").ParamType(OPTIONAL).DataTypeList({ge::DT_INT32})`；属性 block_size 默认 0：def.cpp:552 `this->Attr("block_size").AttrType(OPTIONAL).Int(0)`
2. PagedAttention 开关 = block_table 形状是否存在：op_host/fused_infer_attention_score_tiling.cpp:2108 `isPageAttention = context->GetOptionalInputShape(BLOCK_TABLE_INDEX) != nullptr`；BLOCK_TABLE_INDEX = 14：op_host/fused_infer_attention_score_tiling_index.h:38
3. decode 路由条件 queryS == 1：op_host/fused_infer_attention_score_tiling.cpp:1562-1566（IsGqaIfa，BSH/BNSD/BSND 等布局下 `if (queryS == 1) return true`）；三分发 ：2127-2141
4. tiling key 区间常量：op_kernel/fused_infer_attention_score_tilingkey.h:17-19 `PFA_FlAG_TILING 1e18 / FIA_FLAG_TILING 1e17 / FAI_FLAG_TILING 5e18`；PFA key = 7 + 1e18：op_host/fused_infer_attention_score_tiling.cpp:877, 918, 922
5. TilingData 字段 blockSize / maxBlockNumPerBatch：op_host/fused_infer_attention_score_tiling.h:59-60；bN2End / gS1End / s2End 数组：同文件 95-97；FIA_MAX_AIC_CORE_NUM = 26：同文件 31
6. IFA 内切块三档 {8192,4096,2048} 与 PA 对齐：attention/incre_flash_attention/op_host/incre_flash_attention_tiling.cpp:2626-2628, 2653-2657；sInnerLoopTimes_ 公式：2659
7. SplitBN 的 bn = batchSize_ * numKvHeads_ * gOuter_：同文件 2359；gOuter_ 默认 1：同文件 407；SplitBN_V0 的 former/tail：2537-2570
8. IsFlashDecode 的 PA 规则 maxActualseq_ <= 1024 返回 false：attention/incre_flash_attention/op_host/incre_flash_attention_tiling_check.cpp:1001-1004；GQA 的 2048 阈值：1043
9. workspace 的 PA 回调 64B×2：attention/incre_flash_attention/op_host/incre_flash_attention_tiling.cpp:2832-2835；mmResUbSize_ 公式：2689-2707
10. kernel 常量 PRE_LAUNCH=2 / MAX_KV_STACK_LEN=512 / Q_TILE_CEIL=128 / L1_MAX_SIZE=524288：op_kernel/kernel_common.hpp:44-50；kvSLoopNumTotal = CeilDiv(kvSeqlen, pagedBlockSize)：op_kernel/flash_attention_regular_decode.h:258
11. PagedAttention 地址翻译 kOffset = blockTableId * blockSize * strideKV + startOffset * strideKV：op_kernel/attn_infra/gemm/block/block_mmad_qk.hpp:176-181
12. sparseMode 枚举 0~4 含义及 5~8 不支持：docs/aclnnFusedInferAttentionScoreV4.md:913-955；blockTable / blockSize / actualSeqLengthsKv 约束：同文档 985-1009
13. gather_pa_kv_cache 功能描述：attention/gather_pa_kv_cache/README.md「功能说明」
待确认项：(a) A2 具体板卡的 GetCoreNumAiv() 值与 CalcTschBlockDim 返回值；(b) IFA 路径 workspace 的精确总字节数（依赖 libapiSize_ 与 matmul tiling）；(c) PFA 路径 s1BasicBlock / s2BasicBlock 对 prefill 例的具体取值；(d) softmax 库函数的 UB 临时区大小。
-->
