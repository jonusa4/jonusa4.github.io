---
title: ops-transformer 算子精读（03）：FlashAttention——online softmax 与 Cube/Vector 协同的巅峰之作
date: 2026-12-14 11:30:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, FlashAttention, Attention, Cube]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）阅读源码整理。所有代码片段均直接摘自仓库，文中的文件路径相对于仓库根目录 `attention/flash_attention_score/`。本文按"主路径"精读：非量化、BF16、`inputLayout=BNSD`、GQA（N2 ≠ N1）、无 mask / 无 dropout / 无 PSE、非 sparse、arch32（Atlas A2/A3）下的 `flash_attention_score_s1s2_bn2gs1.h`。读不到或无法确认的内容一律标注"待确认"。

## 0. 为什么讲这个算子（岗位视角）

大模型训练里，注意力（Attention）是唯一一个计算量和显存都随序列长度**平方**增长的算子。朴素实现要先把 $S_1 \times S_2$ 的分数矩阵 $S = QK^{\top}$ 整个写进显存，再 softmax，再乘 V——S=1024、32 个头、BF16 就是 64 MB 的中间矩阵，S=4096 时直接变成 1 GB。FlashAttention 的贡献只有一个：**永远不把完整的 S 写到显存里**。它把 K/V 切成小块，每算一块就用 online softmax 把结果"滚动"累进输出，中间矩阵只剩 UB 里的一小块。

落到昇腾上，这件事变得更微妙：矩阵乘只能在 Cube 上做，softmax 的 exp / reduce 只能在 Vector 上做，而两者用的是不同的核、不同的内存。所以昇腾版 FlashAttention 不只是"分块 + online softmax"，还是一场 **Cube 算 QK^T → Vector 做 softmax → Cube 算 PV → Vector 归一化** 的接力，中间用三级软件流水把它们叠起来。这就是本篇要讲的东西。

| 岗位 JD 关键词 | 本算子对应的技术点 | 本文对应章节 |
|---|---|---|
| FlashAttention / online softmax / IO-aware | running max / running sum 的递推；`SoftmaxFlashV2` 的 `isUpdate` 开关；`Bmm2ResultMul` + `Add` 的重缩放累加 | §1.2、§4.3 |
| Cube / Vector 协同、混合绑定 | `KERNEL_TYPE_MIX_AIC_1_2`：1 个 Cube 核配 2 个 Vector 核；`bmm1` / `bmm2` 跑在 Cube，`ProcessVec1` / `ProcessVec2` 跑在 Vector | §4.1、§5.1 |
| 多核并行 / Tiling 设计 | 工作单元按 B → N1 → G → S1 块展平，核内 S2 分块循环；`s1BasicBlock` / `s2BasicBlock` 的取值规则 | §3.3、§4.3 |
| GQA / MQA | 同组 G 个 q 头共享一个 KV 头：K/V 的偏移只按 KV 头索引计算 | §2.1、§4.3 |
| 软件流水 / 双缓冲 | `extraInfo[3]` 三级流水、`stage1PingBuf/stage1PongBuf` 乒乓、`MTE3_MTE2` 事件同步 | §4.3、§5.2 |
| Layout / 变长输入 | BNSD / BSND / BSH / SBH / TND 五种 layout 的偏移公式；Tiling 依赖 Device 侧张量 | §2.1、§3.1 |

## 1. 算子是什么

### 1.1 基本信息

| 项 | 内容 |
|---|---|
| 算子名 | `FlashAttentionScore`（接口 `aclnnFlashAttentionScore`，目录 `attention/flash_attention_score`） |
| 类别 | 训练场景的注意力前向：输出 `attentionOut` 以及反向要用的 `softmaxMax` / `softmaxSum` |
| 数学 | $O = \mathrm{softmax}\left( Q K^{\top} / \sqrt{d} \right) V$，按 KV 长度分块、online softmax 滚动计算 |
| 输入 dtype | query / key / value：FLOAT16、BFLOAT16、FLOAT32（`docs/aclnnFlashAttentionScore.md` 参数表）；A3 训练系列不支持 FLOAT8_E5M2 / E4M3FN / HIFLOAT8（`README.md:176`） |
| layout | README 约束说明以 BSND、BNSD 为例，BSH / SBH 下 H = N×D；`README.md:196` 的调用说明把 TND 单列为"非 TND 场景之外"的调用 |
| shape 约束 | B ∈ [1, 2M]（有 prefix 时 ≤ 2K）、N ∈ [1, 256]、S ∈ [1, 1M]、D ∈ [1, 768]（FP8 时 ≤ 128）（`README.md:182-186`） |
| 芯片 | kernel 按 arch32 / arch35 各有一套 tiling（`op_host/arch32/`、`op_host/arch35/`，UT 目录同样分 `arch32` / `arch35`）；完整产品矩阵见 README 产品支持表（待确认） |
| 接口 | 两段式：`aclnnFlashAttentionScoreGetWorkspaceSize` + `aclnnFlashAttentionScore` |

### 1.2 数学定义：从朴素 Attention 到 online softmax

标准缩放点积注意力，对单个头、单行 query $i$：

$$ s_{ik} = \frac{q_i \cdot k_k}{\sqrt{d}}, \quad p_{ik} = \frac{\exp(s_{ik})}{\sum_{k'} \exp(s_{ik'})}, \quad o_i = \sum_{k} p_{ik} \, v_k $$

朴素做法要物化整个 $S = [S_1, S_2]$。FlashAttention 把 K、V 沿 $S_2$ 切成长度 $B_c$ 的块（本文例子里 $B_c = 128$），对每个 query 行维护三个"滚动量"：历史最大值 $m$、历史指数和 $\ell$、历史加权和 $o$（一个 $d$ 维向量）。处理第 $j$ 块时：

$$ m_i^{(j)} = \max\left( m_i^{(j-1)}, \; \max_{k \in \mathrm{blk}_j} s_{ik} \right) $$

$$ \alpha_i^{(j)} = \exp\left( m_i^{(j-1)} - m_i^{(j)} \right) $$

$$ \ell_i^{(j)} = \alpha_i^{(j)} \, \ell_i^{(j-1)} + \sum_{k \in \mathrm{blk}_j} \exp\left( s_{ik} - m_i^{(j)} \right) $$

$$ o_i^{(j)} = \alpha_i^{(j)} \, o_i^{(j-1)} + \sum_{k \in \mathrm{blk}_j} \exp\left( s_{ik} - m_i^{(j)} \right) v_k $$

$$ O_i = o_i^{(J)} \, / \, \ell_i^{(J)} $$

初值 $m^{(0)} = -\infty$、$\ell^{(0)} = 0$、$o^{(0)} = 0$。最后一个块处理完再除以 $\ell$，就得到和朴素 softmax 完全一致的结果（数学上等价，数值上更稳，因为每块都减了当前最大值）。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：online softmax 的"在线"体现在两件事上。① 每来一块新的分数，先用 <b>新块的最大值</b> 去更新历史最大值，算出重缩放因子 α = exp(m_old − m_new)；② 历史累加和 ℓ 和历史输出 o 都要<b>先乘 α 再加新块的贡献</b>。这样任何时刻 UB 里只需要当前这一个 [128 × 128] 的分数块，以及每行一个 m、一个 ℓ、一行 o——完整的 S × S 矩阵从未存在过。
</div>

对照源码，这三样东西各有名字（`op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h`）：$m$ 是 `softmaxMaxBuf`，$\ell$ 是 `softmaxSumBuf`，$\alpha$ 是 `softmaxExpBuf`，$o$ 是 `vec2Res`；"先乘 α"是 `Bmm2ResultMul`，"再加新块"是紧随其后的 `Add`，"最后除以 ℓ"是 `Bmm2ResultDiv`（§4.3 逐段看代码）。

### 1.3 贯穿全文的 shape 例子

全文用这一组 shape（取自 SERIES-GUIDE 的"训练注意力"推荐值，GQA）：

<div style="display:flex;gap:4px;align-items:center;margin:8px 0;flex-wrap:wrap;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">q [B=1, N2=32, S1=1024, D=128]</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">k [B=1, N1=8, S2=1024, D=128]</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">v [B=1, N1=8, S2=1024, D=128]</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">attentionOut [1, 32, 1024, 128]</span>
  <span style="background:#f3e5f5;padding:4px 8px;border-radius:4px;">softmaxMax / softmaxSum [1, 32, 1024, 1] fp32</span>
</div>

| 张量 | 元素数 | 字节数（BF16，2 B） | 说明 |
|---|---|---|---|
| q | 1 × 32 × 1024 × 128 = 4,194,304 | 8 MB | 32 个 query 头 |
| k | 1 × 8 × 1024 × 128 = 1,048,576 | 2 MB | 8 个 KV 头 |
| v | 1 × 8 × 1024 × 128 = 1,048,576 | 2 MB | 与 k 同 shape |
| attentionOut | 1 × 32 × 1024 × 128 = 4,194,304 | 8 MB | 与 q 同 shape |
| softmaxMax / softmaxSum | 1 × 32 × 1024 × 1 = 32,768 | 各 128 KB（fp32） | 每 query 行一个 max、一个 sum |
| 朴素法中间矩阵 S | 1 × 32 × 1024 × 1024 = 33,554,432 | **64 MB**（BF16）/ 128 MB（fp32） | FlashAttention 从不物化它 |

由这组数字派生、后文反复用到的量：

- **GQA 分组数** G = N2 / N1 = 32 / 8 = 4：每个 KV 头服务 4 个 q 头。
- **Q 分块** s1BasicBlock = 128、**KV 分块** s2BasicBlock = 128（规则见 §3.3，源码 `op_host/arch32/flash_attention_score_tiling_general.cpp:3181-3186`）。
- **S1 方向块数** S1o = ceil(1024 / 128) = 8；**S2 方向循环次数** = ceil(1024 / 128) = 8。
- **多核工作单元总数** = B × N1 × G × S1o = 1 × 8 × 4 × 8 = 256（每个单元 = 一个 KV 头、组内一个 q 头、128 行 Q）。假设 24 个 AIC，混合绑定下 48 个 AIV（**假设**，见 §3.3），平均每核 256 / 48 ≈ 5.3 个单元。
- 每个单元每轮 S2 循环的搬运量：Q 块 128 × 128 × 2 B = 32 KB（整块常驻）、K 块 32 KB、V 块 32 KB、输出块 32 KB。

## 2. 工程结构

### 2.1 目录结构（只列关键文件）

| 文件 | 一句话职责 |
|---|---|
| `op_host/flash_attention_score_tiling.cpp`（403 行） | tiling 入口 `TilingFlashAttentionScore`：参数检查 → 空输入快速路径 → 交给 `TilingRegistryArch::DoTilingImpl` 按 arch 分发 |
| `op_host/arch32/flash_attention_score_tiling_general.cpp`（4559 行） | arch32 的真正切分：`CalcS1S2BasicBlock`、`CalcNRatio` 等 |
| `op_host/arch35/flash_attention_score_tiling_basic.cpp` / `_varlen.cpp` / `_regbase.h` | arch35 的三套 tiling（定长 / 变长 / regbase），本文不展开 |
| `op_kernel/flash_attention_score.cpp`（697 行） | kernel 入口 `flash_attention_score`：声明 `KERNEL_TYPE_MIX_AIC_1_2`、按 TilingKey 注册并实例化模板 |
| `op_kernel/arch32/flash_attention_score_tiling.h`（1582 行） | Device 侧 TilingData 结构：`CoreParams`（各轴 Base/Tail/Outer）、`MultiCoreParams`、`InputParams` |
| `op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h`（2545 行） | **主 kernel**：`FlashAttentionScoreS1s2Bn2gs1` 类，文件名即循环顺序——核内 s1s2，核间 bn2g × s1 块 |
| `docs/aclnnFlashAttentionScore.md` | aclnn 接口文档：两段式原型、参数表 |
| `tests/ut/op_api/test_aclnn_flash_attention_score.cpp`、`test_aclnn_flash_attention_score_v4.cpp` | aclnn 层 UT |
| `tests/ut/op_host/arch32/`、`tests/ut/op_host/arch35/`、`test_flash_attention_score_infershape.cpp` | tiling 层 UT（按 arch 分目录）与 infershape UT |

### 2.2 调用链路

```mermaid
flowchart TD
    A["aclnnFlashAttentionScoreGetWorkspaceSize"] --> B["TilingFlashAttentionScore 入口"]
    B --> C["CheckParams 参数检查"]
    C --> D{"IsEmptyInput 空输入"}
    D -- "是" --> E["FA_EMPTY_TILING_KEY 预留 100MB workspace"]
    D -- "否" --> F["TilingRegistryArch.DoTilingImpl 按 arch 分发"]
    F --> G["arch32 general.cpp CalcS1S2BasicBlock 算 s1 s2 分块"]
    G --> H["写入 TilingData coreParams multiCoreParams inputParams"]
    H --> I["aclnnFlashAttentionScore 下发 kernel"]
    I --> J["flash_attention_score 入口 MIX_AIC_1_2"]
    J --> K["FlashAttentionScoreS1s2Bn2gs1.Init SetTiling"]
    K --> L["Process 主循环"]
    L --> M["IterateBmm1 Cube 算 QK 转置"]
    M --> N["ProcessVec1 Vector 做 softmax"]
    N --> O["IterateBmm2 Cube 算 PV"]
    O --> P["ProcessVec2 Vector 重缩放累加与归一化"]
```

Host 侧入口的三段逻辑很清楚（`op_host/flash_attention_score_tiling.cpp:345-372`）：

```cpp
// op_host/flash_attention_score_tiling.cpp:345-372
ASCENDC_EXTERN_C ge::graphStatus TilingFlashAttentionScore(gert::TilingContext *context)
{
    OP_LOGW(context, "Start registering tiling.");
    if (CheckParams(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // ... 省略：取 platformInfo、判空 ...
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510) {
        if (IsEmptyInputRegbase(context)) {   // 3510（regbase）有自己的空输入路径
            return ge::GRAPH_SUCCESS;
        }
    } else {
        if (IsEmptyInput(context)) {
            return ge::GRAPH_SUCCESS;
        }
    }
    auto resultCode = TilingRegistryArch::GetInstance().DoTilingImpl(context);
    return resultCode;
}
```

为什么空输入要单独处理？query 或 key 的元素数为 0 但输出不为空时（比如 S2 = 0），输出必须被填成 0 而不是随机值，这只需要按 `aivNum` 均分搬零，不需要走完整的 attention 流程。这条路径设 `FA_EMPTY_TILING_KEY`、用 `CalcTschBlockDim` 设核数，并预留 100 MB workspace（`:336-339`）。

### 2.3 layout 与 GQA

**layout**。README 约束说明里以 BSND、BNSD 为例（`README.md:182`），接口文档 query 行列出 `[BNSD]、[BSND]、[BSH]、[SBH]`（`docs/aclnnFlashAttentionScore.md:97`），调用说明把 TND 作为另一类场景（`README.md:196`）。主 kernel 用 `layOutType` 模板参数在编译期选偏移公式，从 K 的偏移（`SetBmm1TensorB`，`flash_attention_score_s1s2_bn2gs1.h:1196-1215`）可以直接读出四种 layout 的内存排布：

| kernel 枚举 | 源码注释 | 内存排布 | K 的偏移公式（源码） |
|---|---|---|---|
| `LAYOUT_BSH` | "BSH/BSND" | `[B, S, N, D]`，BSH 时 H = N×D | `b×(N×S2×D) + s2×(N×D) + n×D` |
| `LAYOUT_SBH` | "SBH/SBND" | `[S, B, N, D]` | `s2×(B×N×D) + b×(N×D) + n×D` |
| `LAYOUT_BNSD` | "bnsd" | `[B, N, S, D]`，本文主线 | `b×(N×S2×D) + n×(S2×D) + s2×D` |
| `LAYOUT_TND` | "TND" | `[T, N, D]`，T = 各 batch 序列长度之和 | 用 `s2SizeAcc`（batch 起点的累计长度）代替 `b × S2` |

TND 和另外三种的本质区别：TND 没有 B 维，第 b 个 batch 的起点是前 b−1 个 batch 的长度累加（源码里的 `s1SizeAcc` / `s2SizeAcc`），所以 tiling 必须读到 Device 侧的 `actualSeqLengths` 才能算——这也是 §3.1 里 `TilingInputsDataDependency` 存在的原因。

**GQA**。q 是 `[B, N2, S1, D]`，k / v 是 `[B, N1, S2, D]`，N2 是 N1 的整数倍，记 G = N2 / N1（MQA 是 G = N2 的特例，N1 = 1）。源码里没有 `numKeyValueHeads` 这个参数名（本文读到的 `aclnnFlashAttentionScore` 接口只有 `headNum`，`numKeyValueHeads` 是否出现在 V2 接口待确认），GQA 关系完全由 q 和 k 的 shape 推出。主 kernel 用两个索引表达它（`ComputeAxisIdx`，`:985-994`）：

```cpp
// op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:985-994
::ComputeAxisIdx(int64_t multiCoreInnerIdx)
{
    // 计算轴的idx
    this->boIdx = multiCoreInnerIdx / this->n2GS1o;
    this->n2oIdx = multiCoreInnerIdx % this->n2GS1o / this->gS1o;
    this->goIdx = multiCoreInnerIdx % this->gS1o / this->tilingData->coreParams.s1OuterSize;
    this->s1oIdx = multiCoreInnerIdx % this->tilingData->coreParams.s1OuterSize;
    this->s1Size = this->tilingData->inputParams.s1Size;
    this->s2Size = this->tilingData->inputParams.s2Size;
}
```

变量名容易误导：`n2oIdx` 虽然叫 n2，**实际是 KV 头（组）的索引**，范围 [0, N1)；`goIdx` 是组内 q 头的索引，范围 [0, G)。证据在 BNSD 的 Q 偏移（`Bmm1SetTensorA`，`:1137-1149`）：`n2Offset = n2oIdx × gS1D`、`gOffset = goIdx × s1D`，即 q 头编号 = n2oIdx × G + goIdx；而 K 的偏移只用了 `n2Offset = n2oIdx × s2D`（`:1209`）——同一个 `n2oIdx`，对 q 是"G 个头的起点"，对 k 就是"那一个 KV 头"。这正是 GQA 的全部含义：同组的 G 个 q 头共享同一份 K / V。

本例 G = 32 / 8 = 4。`CalcNRatio`（`general.cpp:3192-3200`）默认 `nRatio = 8`，个别 S2 / D 组合下取 5 或 6；它的精确语义（是否限制每组同时处理的 q 头数）待确认，本例 G = 4 ≤ 8 不受影响。

### 2.4 Host 与 Device 的契约：TilingData + TilingKey

Host 侧通过 `context->GetTilingData<FlashAttentionScoreTilingData>()` 写结构体，Device 侧用 `REGISTER_TILING_DEFAULT(FlashAttentionScoreGeneralTilingData)` 声明默认结构（`op_kernel/flash_attention_score.cpp:396`）。主 kernel 真正消费的字段集中在三组（`op_kernel/arch32/flash_attention_score_tiling.h`）：

| 字段组 | 关键字段（源码） | 含义 |
|---|---|---|
| `coreParams`（`CoreParams`，`:991-1021`） | `s1BaseSize / s1BaseTailSize / s1OuterSize`、`s2BaseSize / s2BaseTailSize / s2OuterSize`、`s1Vec2BaseSize / s1Vec2OuterSize`、`dBaseSize / dOuterSize`、`bBaseSize / bOuterSize`、`n2BaseSize / n2OuterSize`、`gBaseSize / gOuterSize`、`nRatio`、`dRopeSize`、`d2Size` | 每个轴切成"基本块 + 尾块"，`OuterSize` 是块数；Host 侧叫 `s1BasicBlock` / `s2BasicBlock`，到 Device 侧改名为 `s1BaseSize` / `s2BaseSize` |
| `multiCoreParams` | `splitFactorSize`、`totalSize` | 多核：`totalSize` 是工作单元总数，`splitFactorSize` 是每核连续分到的单元数 |
| `inputParams` | `s1Size`、`s2Size`、`layoutType`、`scaleValue`、`pseType`、`sparseType`、`attenMaskS2Size`、`needSinkOp`、`gSize` | 问题本身的描述 |

**TilingKey**。这个算子的 key 不是单个整数，而是"模板键"：Host 用 `GET_TPL_TILING_KEY(TILING_KEY_1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1)` 填 13 个字段（`op_host/flash_attention_score_tiling.cpp:268`），Device 侧的 `flash_attention_score` 则是一个带 20 个模板参数的 `__global__` 模板（`op_kernel/flash_attention_score.cpp:380-383`）：`KernelTypeKey, UB0, UB1, Block, ImplMode, DataType, Layout, Bmm1Format, Bmm2Source, Sparse, BigDoubleBuffer, HasDropOut, HasAttenMask, HasPse, EnableL1Reuse, HasRope, MatmulPolicyType, S1TemplateType, S2TemplateType, dTemplateSize`。每一种组合实例化一份特化 kernel：layout、dtype、有无 mask / dropout / PSE 这些在编译期就定下来，循环里不用再 if。`KernelTypeKey == 1` 走空输入的 `FlashAttentionScoreTilingData`（`:397-400`，`REGISTER_TILING_FOR_TILINGKEY("(TILING_KEY_VAR == 0x1)")`）；13 个 key 字段与 20 个模板参数的逐项映射规则本文未读到（待确认）。

## 3. Host 侧：Tiling 设计

### 3.1 算子注册与 tiling 依赖的 Device 输入

```cpp
// op_host/flash_attention_score_tiling.cpp:374-401
static ge::graphStatus TilingPrepareForFlashAttentionScore(gert::TilingParseContext *context)
{
    // ... 省略：取 platformInfo、compileInfoPtr 并判空 ...
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2CacheSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FlashAttentionScore)
    .Tiling(TilingFlashAttentionScore)
    .TilingInputsDataDependency({7, 8, 9, 10, 11})
    .TilingParse<FlashAttentionScoreCompileInfo>(TilingPrepareForFlashAttentionScore);
```

两个细节值得说。第一，`TilingParse` 在编译期把 `aivNum / aicNum` 和 UB / L1 / L0C / L2 容量缓存进 `FlashAttentionScoreCompileInfo`，后面所有分块都是"从容量的反推"，而不是硬编码。第二，`TilingInputsDataDependency({7, 8, 9, 10, 11})`：按 kernel 入口的 GM 参数顺序（`op_kernel/flash_attention_score.cpp:385-392`），下标 7 到 11 分别是 `prefix`、`actualSeqLengths`、`actualSeqLengthsKv`、`qStartIdx`、`kvStartIdx`——tiling 阶段要把这些 **Device 侧张量**拷回 Host 读内容，否则变长场景算不出每个 batch 的 S。

### 3.2 Tiling 模板划分表

本文只读到 arch32 的 `flash_attention_score_tiling_general.cpp`，它内部按策略类划分（`CalcS1S2BasicBlock` 是虚函数，各策略类各自 `override`）。从 kernel 的 20 个模板参数能反推出划分的维度：

| 划分维度（模板参数） | 取值 | 对 tiling 的影响 |
|---|---|---|
| `Layout` | BSH / SBH / BNSD / TND | 偏移公式不同；TND 要读 `actualSeqLengths` |
| `DataType` | FP16 / BF16 / FP32 | UB 里每个元素 2 B 还是 4 B，直接影响分块大小 |
| `Sparse` | 非 sparse / 左上 / 右下 / 带状（具体枚举待确认） | `GetS1LoopRange` / `GetS2LoopRange` 收缩每行的有效 S2 范围 |
| `HasAttenMask` / `HasDropOut` / `HasPse` | 有 / 无 | Vec1 多一段 mask / dropout / 位置编码的 Vector 计算 |
| `Bmm1Format` | ND / NZ | `s2Size % 64 != 0` 且 `dSize != 64` 时 BMM1 结果按 NZ 出，Vec1 要先 NZ→ND（`general.cpp:3187-3189`） |
| `EnableL1Reuse` | 有 / 无 | 主循环换成"L1 复用 + 乒乓配对"的那一支（`Process` 的 `if constexpr (enableL1Reuse)`） |
| `S1TemplateType` / `S2TemplateType` / `dTemplateSize` / `MatmulPolicyType` / `UB0` / `UB1` / `Block` / `ImplMode` / `Bmm2Source` / `BigDoubleBuffer` / `HasRope` | 待确认 | 分别控制 matmul 模板、UB 分配、RoPE 等 |

arch35 另有 `flash_attention_score_tiling_basic.cpp`（定长）、`_varlen.cpp`（变长）、`_regbase.h` 三套，其 `s1BasicBlock` 取 64 / 128、`s2BasicBlock` 取 128 / 256 / 512（`arch35/flash_attention_score_tiling_basic.cpp:41-113`），本文不展开。

### 3.3 用 §1.3 的 shape 算一遍 tiling

S1 / S2 分块的取值规则（`op_host/arch32/flash_attention_score_tiling_general.cpp:3179-3190`）：

```cpp
// op_host/arch32/flash_attention_score_tiling_general.cpp:3179-3190
void CalcS1S2BasicBlock([[maybe_unused]] const BufferNum &bufferNum) override
{
    s1BasicBlock = std::min(64L, alignedS1);
    // d轴为64
    if (bSize * n1Size * gSize * CeilDiv(s1Size, s1BasicBlock) > static_cast<int64_t>(aivNum)) {
        s1BasicBlock = std::min(128L, alignedS1);
    }
    s2BasicBlock = std::min(128L, alignedS2);
    if (s2Size % S2_NZTOND_SIZE_64 != 0 && dSize != D_SPECIFIC_SIZE) {
        tilingKeyBmm1Format = CubeFormatEnum::NZ;
    }
}
```

设计意图：Q 的块先取 64 行；如果按 64 行切出来的工作单元数（B × N1 × G × ceil(S1/64)）已经超过 Vector 核数，说明并行度够用，就把块放大到 128 行，减少循环开销、提高 Cube 利用率。KV 的块固定不超过 128，因为 softmax 的中间量（分数块）要整个装进 UB。代入本例：

| 量 | 算式 | 结果 |
|---|---|---|
| 按 64 行切的工作单元数 | 1 × 8 × 4 × ceil(1024 / 64) = 1 × 8 × 4 × 16 | 512 |
| 512 > aivNum（假设 48）？ | 是 | `s1BasicBlock` 放大到 **128** |
| `s2BasicBlock` | min(128, 1024) | **128** |
| S1 方向块数 `s1OuterSize` | ceil(1024 / 128) | 8 |
| 每块 S2 循环次数 | ceil(1024 / 128) | 8 |
| 工作单元总数 `totalSize` | B × N1 × G × S1o = 1 × 8 × 4 × 8 | **256** |
| 每核单元数（假设 48 个 AIV） | 256 / 48 | ≈ 5.3，核内连续切 5 或 6 个 |
| 每核 S2 循环总次数 | 5.3 × 8 | ≈ 43 次 BMM1 + softmax + BMM2 |

核怎么拿到自己的那一段？`Process` 开头三行（`flash_attention_score_s1s2_bn2gs1.h:773-781`）：`multiCoreInnerOffset = blockIdx × splitFactorSize`，`multiCoreInnerLimit = min(offset + splitFactorSize, totalSize)`——每核拿 **连续** 的一段工作单元，最后一个核可能拿不满。`splitFactorSize` 在 Host 侧如何由 `totalSize / aivNum` 取整得到，本文未读到（待确认）。

<div style="display:flex;gap:4px;align-items:center;margin:8px 0;flex-wrap:wrap;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">Q 的 S1=1024 → 切成 8 个 s1BasicBlock=128 行的块</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">K/V 的 S2=1024 → 每块 Q 要循环 8 个 s2BasicBlock=128 的 KV 块</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">每个 (b, kv头, 组内q头, Q块) 是一个工作单元，共 256 个</span>
</div>

```mermaid
flowchart LR
    subgraph SG0["核 0 blockIdx 0 分到连续 6 个单元"]
        U0["单元 0 b0 kv0 g0 s1块0"]
        U1["单元 1 b0 kv0 g0 s1块1"]
        U5["... 到单元 5"]
    end
    subgraph SG1["核 1 分到接下来 6 个单元"]
        U6["单元 6 b0 kv0 g1 s1块2"]
        U7["单元 7 ..."]
    end
    subgraph SG42["核 42 只分到 4 个单元 其余核空闲 假设 48 AIV"]
        U250["单元 250 ..."]
        U255["单元 255 b0 kv7 g3 s1块7"]
    end
    U0 --> L["核内对每个单元循环 8 个 S2 块"]
    L --> S0["S2 块 0 K 0到127 V 0到127"]
    S0 --> S1["S2 块 1 K 128到255"]
    S1 --> S7["... S2 块 7 K 896到1023"]
```

### 3.4 workspace 大小

空输入路径直接预留 100 MB（`op_host/flash_attention_score_tiling.cpp:337-339`：`workspaces[0] = VALUE_100 * VALUE_1024 * VALUE_1024`，注释"workspace上预留100M"）。正常路径的 workspace 由 arch32 的 tiling 实现计算，通过 `context->GetWorkspaceSizes(1)` 写入（只有一个 workspace 段）；具体算式本文未读到（待确认）。从主 kernel 看，BMM1 / BMM2 的结果都落在 UB（`stage1Res`、`mm2Res`），workspace 主要服务于 matmul 的分块搬运和 TND 的变长索引，而不是存放分数矩阵——这和"不物化 S"的设计是一致的。

## 4. Device 侧：Kernel 设计

### 4.1 kernel 入口与按 key 分发

```cpp
// op_kernel/flash_attention_score.cpp:379-400
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
template<uint8_t KernelTypeKey, uint8_t UB0, uint8_t UB1, uint8_t Block, uint8_t ImplMode,
    uint8_t DataType, uint8_t Layout, uint8_t Bmm1Format, uint8_t Bmm2Source, uint8_t Sparse, uint8_t BigDoubleBuffer,
    bool HasDropOut, bool HasAttenMask, bool HasPse, bool EnableL1Reuse, bool HasRope,
    uint8_t MatmulPolicyType, uint8_t S1TemplateType, uint8_t S2TemplateType, uint8_t dTemplateSize>
__global__ __aicore__ void
flash_attention_score(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pse,
                      /* ... 省略：其余 GM 入参与输出 ... */ __gm__ uint8_t *tiling)
{
    TPipe tPipe;
    AscendC::SetMaskNorm();
    REGISTER_TILING_DEFAULT(FlashAttentionScoreGeneralTilingData);
    if constexpr (KernelTypeKey == 1) {
        REGISTER_TILING_FOR_TILINGKEY("(TILING_KEY_VAR == 0x1)", FlashAttentionScoreTilingData);
        GET_TILING_DATA_WITH_STRUCT(FlashAttentionScoreTilingData, tiling_data_in, tiling);
        // ... 省略：空输入路径 ...
```

第一行 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` 是整个算子的硬件前提：任务按"**1 个 AIC（Cube 核）绑定 2 个 AIV（Vector 核）**"的混合模式启动，一个 block 内 Cube 和 Vector 共享同一份 tiling、同一个流水线，由框架保证它们看到同一个 `blockIdx`。主 kernel 的 `Init` 里有一行与之呼应（`flash_attention_score_s1s2_bn2gs1.h:379-381`）：

```cpp
// op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:379-381
        this->blockIdx = GetBlockIdx();
    } else {
        this->blockIdx = GetBlockIdx() * 2;
```

即在某些模式下 Vector 侧用 `blockIdx × 2` 把"一个 AIC 对应的两个 AIV"展开成两个逻辑核。这正是 §3.3 里"假设 24 个 AIC 则 48 个 AIV"的来源。

### 4.2 数据流：Cube 与 Vector 的接力

```mermaid
flowchart LR
    Q["GM q 块 128 行 32KB"] --> C1["Cube bmm1 Q 乘 K 转置"]
    K["GM k 块 128 行 32KB"] --> C1
    C1 --> S["UB 分数块 128 乘 128 stage1PingBuf 32KB"]
    S --> V1["Vector ProcessVec1 乘 scale 做 mask SoftmaxFlashV2"]
    MS["softmaxMaxBuf softmaxSumBuf softmaxExpBuf 每行一个 fp32"] --> V1
    V1 --> P["UB P 块 stage1Res"]
    P --> C2["Cube bmm2 P 乘 V"]
    Vg["GM v 块 128 行 32KB"] --> C2
    C2 --> Oj["UB 部分和 mm2Res"]
    Oj --> V2["Vector ProcessVec2 乘 alpha 加旧累加 末块除以 sum"]
    OA["vec2Res 滚动累加器"] --> V2
    V2 --> OA
    V2 --> OUT["GM attentionOut 32KB softmaxMax softmaxSum 各 512B"]
```

一次 S2 迭代的数据走了一个"Z"字：Q、K 进 Cube，分数块落 UB；Vector 在 UB 里做 softmax，P 留在 UB；P、V 再进 Cube，部分和落 UB；Vector 把部分和滚进累加器。GM 只在头尾出现一次——Q 块读一次、K/V 块各读一次、输出写一次，中间没有东西回 GM。

### 4.3 核心计算步骤

**(a) Process 主循环：三级软件流水。** 主路径（非 L1 复用）在 `Process()` 的 else 分支（`:902-967`）：

```cpp
// op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:902-967（有删节）
    } else {
        bool notSecondLast = true;
        bool notLast = true;
        multiCoreInnerLimit += 2;                 // 多走 2 轮空转，把流水线里的尾巴排空
        for (int64_t multiCoreInnerIdx = multiCoreInnerOffset; multiCoreInnerIdx < multiCoreInnerLimit;
             multiCoreInnerIdx++) {
            // ... 省略：最后两轮置 notLastTwoLoop = false，不再发起 BMM1 ...
            this->ComputeAxisIdx(multiCoreInnerIdx);           // 展平索引 → b / kv头 / 组内q头 / s1块
            this->GetS2LoopRange(false, false);                 // sparse 场景收窄 S2 范围
            s2LoopLimit = CeilDiv(this->s2EndIdx - this->s2StartIdx, s2BaseNratioSize) - 1;
            for (int64_t s2LoopCount = 0; s2LoopCount <= s2LoopLimit; s2LoopCount++) {
                if (taskId >= 1 && notLast) {
                    WaitBmm1Result(extraInfo[(taskId + 2) % 3]);     // 等 第 i-1 个 task 的 BMM1
                }
                if (notLastTwoLoop) {
                    this->SetExtraInfo(extraInfo[taskId % 3], taskId, s2LoopCount, s2LoopLimit, multiCoreInnerIdx, false);
                    this->IterateBmm1(extraInfo[taskId % 3], this->bmm1);   // 发起 第 i 个 task 的 BMM1（Cube）
                }
                if (taskId > 0 && notLast) {
                    this->ProcessVec1(extraInfo[(taskId + 2) % 3]);        // 第 i-1 个 task 的 softmax（Vector）
                    AscendC::SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
                }
                if (taskId > 1) {
                    WaitBmm2Result();                                     // 等第 i-2 个 task 的 BMM2
                }
                if (taskId > 0 && notLast) {
                    AscendC::WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
                    this->IterateBmm2(extraInfo[(taskId + 2) % 3]);        // 第 i-1 个 task 的 BMM2（Cube）
                }
                if (taskId > 1) {
                    this->ProcessVec2(extraInfo[(taskId + 1) % 3]);        // 第 i-2 个 task 的累加/归一化（Vector）
                }
                taskId++;
            }
        }
    }
```

流水的单位是"一个 S2 块"（一个 task）。第 `taskId = i` 轮循环里同时发生四件事：Cube 发起第 i 块的 QK^T，Vector 处理第 i−1 块的 softmax，Cube 发起第 i−1 块的 PV（它依赖第 i−1 块的 P，所以 softmax 刚好排在它前面），Vector 把第 i−2 块的 PV 结果滚进累加器。`extraInfo[3]` 是三个 task 的元数据槽位，`(taskId + 2) % 3` 是 i−1、`(taskId + 1) % 3` 是 i−2。`MTE3_MTE2` 事件对保证 Vec1 写到 UB 的 P 在 BMM2 读取之前完成。

```mermaid
flowchart LR
    subgraph T0["循环第 i 轮"]
        A0["Cube BMM1 第 i 块"] --> B0["Vector Vec1 第 i-1 块"] --> C0["Cube BMM2 第 i-1 块"] --> D0["Vector Vec2 第 i-2 块"]
    end
    subgraph T1["循环第 i+1 轮"]
        A1["Cube BMM1 第 i+1 块"] --> B1["Vector Vec1 第 i 块"] --> C1["Cube BMM2 第 i 块"] --> D1["Vector Vec2 第 i-1 块"]
    end
    D0 -. "同一块数据下一步" .-> A1
```

**(b) QK^T（Matmul 1，Cube）。** `IterateBmm1` 先算偏移、设 A/B，再 `IterateAll`。BNSD 下 K 的偏移与形状设置（`SetBmm1TensorB`，`:1206-1219`）：

```cpp
// op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:1206-1219
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_BNSD) {
        // BNSD
        bOffset = extraInfo.boIdx * this->n2S2D;
        n2Offset = extraInfo.n2oIdx * this->s2D;
        s2Offset = extraInfo.s2StartIdx * dSize + extraInfo.s2LoopCount * this->s2BaseNratioD;
    } // ... 省略：TND 分支 ...
    int64_t kCoreOffset = bOffset + n2Offset + s2Offset;
    bmm1.SetTensorB(this->keyGm[kCoreOffset], true);          // true：转置，即 K 的转置
    bmm1.SetTail(extraInfo.s1RealSize, extraInfo.s2RealSize, dSize);
```

`SetTensorB(..., true)` 的第二个参数就是"K 要转置"；`SetTail(M, N, K)` 给出这一次 matmul 的真实形状。A 是 `queryGm[qCoreOffset]`（`Bmm1SetTensorA`，`:1151`），BNSD 下 `qCoreOffset = b×N2×S1×D + n2oIdx×G×S1×D + goIdx×S1×D + s1oIdx×128×D`。所以 **QK^T 的 M = s1BasicBlock、N = s2BasicBlock、K = D**；本例 128 × 128 × 128。

**(c) online softmax（Vector）。** `ProcessVec1` 先把 Cube 的结果搬进 UB，乘 scale，再做 softmax（`:1301-1311`）：

```cpp
// op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:1301-1311
        this->GetBmm1Result(extraInfo, actualUseTensor, loopIdx);       // BMM1 结果 → UB（MTE2）
        // mul需要等bmm结果搬完
        AscendC::SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        AscendC::WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        this->CopyInAttenMask(extraInfo, loopIdx, -1);
        if (this->tilingData->inputParams.pseType != (uint32_t)PseTypeEnum::PSE_OUTER_ADD_MUL_TYPE) {
            AscendC::PipeBarrier<PIPE_V>();
            Muls(stage1PingTensor, actualUseTensor, static_cast<T>(this->tilingData->inputParams.scaleValue),
                 extraInfo.vec1S1RealSize * extraInfo.s2AlignedSize);   // 乘 1/sqrt(d)
        }
```

真正的递推在 `SoftMaxCompute`（`:1919-2018`），靠 `SoftmaxFlashV2` 的第二个模板参数区分首块和后续块：

```cpp
// op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:1955-1964 与 1999-2000（有删节）
    if (unlikely(extraInfo.s2LoopCount == 0 && !hasSink)) {
        // 首块：没有历史 max/sum，isUpdate = false
        SoftMaxTiling newTiling = AscendC::SoftMaxFlashV2TilingFuncImpl(extraInfo.vec1S1RealSize,
                                extraInfo.s2AlignedSize, sizeof(T), sizeof(T), apiTmpBuffer.GetSize() / sizeof(T),
                                false, true, false, true);
        SoftmaxFlashV2<T, false, true, true, false, SOFTMAX_REDUCE_CFG>(srcTensor, sumUb, maxUb, srcTensor, expUb,
                                                                       sumUb, maxUb, apiTmpBuffer, newTiling);
    } else {
        // 后续块：读旧 max/sum，算新 max/sum，并输出重缩放因子 expUb = exp(m_old - m_new)
        SoftmaxFlashV2<T, true, true, true, false, SOFTMAX_REDUCE_CFG>(srcTensor, sumUb, maxUb, srcTensor, expUb,
                                                                      sumUb, maxUb, apiTmpBuffer, newTiling);
    }
```

参数顺序是 `(输入 src, 输入 sum, 输入 max, 输出 dst, 输出 exp, 输出 sum', 输出 max', tmp, tiling)`：首块（`isUpdate=false`）忽略输入的 sum/max，直接算出一块的 max、sum，exp 不需要；后续块（`isUpdate=true`）用旧 max、旧 sum 算出新 max、新 sum，并把 §1.2 里的 $\alpha$ 写进 `expUb`。三个状态 buffer 都是"每行一个数"（`maxSumShape = [vec1S1RealSize, softmaxReduceSize]`，`:1928`），本例 128 行、`softmaxReduceSize = 1` 时各 128 个 fp32 = 512 B。

**(d) PV（Matmul 2，Cube）。** `IterateBmm2`（`:2145-2155`）：

```cpp
// op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:2145-2155
    this->bmm2.SetOrgShape(extraInfo.s1RealSize, this->mm2Kb, extraInfo.s2AlignedSize, this->mm2Kb, this->d2Size);
    this->bmm2.SetTensorA(this->stage1Res[extraInfo.taskIdMod2]);      // A = P（softmax 结果，来自 UB，乒乓）
    this->bmm2.SetTensorB(this->valueGm[vCoreOffset]);                 // B = V，不转置
    this->bmm2.SetTail(extraInfo.s1RealSize, this->d2Size, extraInfo.s2RealSize);
    if constexpr (enableL1Reuse) {
        // ... 省略 ...
    } else {
        this->bmm2.template IterateAll<false>(this->mm2Res[extraInfo.taskIdMod2], false, false, true);
    }
```

**PV 的 M = s1BasicBlock、N = D、K = s2BasicBlock**，本例 128 × 128 × 128。A 矩阵直接从 UB 取（`stage1Res`，按 `taskId % 2` 乒乓），这就是 Ascend C matmul 接口"A 在 UB、B 在 GM"的用法；结果写回 UB 的 `mm2Res`。

**(e) 重缩放累加（Vector）。** `ProcessVec2`（`:2238-2249`）是 §1.2 公式的逐行翻译：

```cpp
// op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:2234-2249
        DataCopy(bmm2ResUb, this->vec2Res[extraInfo.multiCoreInnerIdxMod2][mm2ResOffset], mm2ResCalcSize); // 取旧累加器 o
        AscendC::SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        AscendC::WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        if (unlikely(extraInfo.s2LoopCount == 0)) {
            DataCopy(bmm2ResUb, stage2BufTensor, mm2ResCalcSize);      // 首块：o = P·V
        } else {
            this->Bmm2ResultMul(extraInfo, bmm2ResUb, s1oIdx);         // o = o * alpha
            AscendC::PipeBarrier<PIPE_V>();
            Add(bmm2ResUb, bmm2ResUb, stage2BufTensor, mm2ResCalcSize); // o = o + P·V（本块）
        }
        if (extraInfo.s2LoopCount == extraInfo.s2LoopLimit) {
            Bmm2ResultDiv(extraInfo, s1oIdx);                           // 末块：o = o / sum
            Bmm2DataCopyOut(extraInfo, s1oIdx, mm2ResCalcSize);
            SoftmaxDataCopyOut(extraInfo, s1oIdx);
```

`Bmm2ResultMul`（`:2270-2306`）把每行一个的 α 广播到整行 D 列再逐元素乘——`Brcb` 把 α 复制成 8 份对齐，`Mul` 按 `repeatMaxSize` 分段循环（注释说明这是因为向量指令单次 repeat 最多 255 次）：

```cpp
// op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:2287-2296（有删节）
    if (this->softmaxReduceSize == 1) {
        LocalTensor<T> softmaxTemp = this->softmaxTempBuf.template Get<T>();
        Brcb(softmaxTemp, expUb, (extraInfo.s1RealSize + 7) / 8, {1, 8});   // 每行一个 alpha → 广播
        AscendC::PipeBarrier<PIPE_V>();
        for (int i = 0; i < loop; i++) {   // 沿 D 轴分段，绕开单次 repeat 上限
            Mul(bmm2ResUb[i * repeatMaxSize], softmaxTemp[s1oIdx * extraInfo.vec2S1BaseSize * 8], bmm2ResUb[i * repeatMaxSize], repeatMaxSize, extraInfo.vec2S1RealSize, repeatParams);
        }
```

`Bmm2ResultDiv`（`:2312-2341`）用同样的 `Brcb + Div` 把每行的 sum 广播后做除法，然后 `Bmm2DataCopyOut` 写 `attentionOut`、`SoftmaxDataCopyOut` 写 `softmaxMax / softmaxSum`——这两个输出正是反向 `flash_attention_score_grad` 重新计算 P 所需的全部信息。

### 4.4 用 §1.3 的 shape 走一遍单个核的执行

取核 0 的第 1 个工作单元：b = 0、KV 头 0、组内 q 头 0、Q 的第 0 块（第 0～127 行）。

| 步骤 | 本例的数字 | 搬运 / 计算量 |
|---|---|---|
| 取 Q 块 | 128 行 × 128 列 | 128 × 128 × 2 B = 32 KB，整个单元只读一次 |
| S2 循环 | ceil(1024 / 128) = 8 轮 | 每轮：BMM1 + Vec1 + BMM2 + Vec2 |
| 每轮 BMM1 | Q[128×128] × K_j^T[128×128]，M=128、N=128、K=128 | K 块 32 KB；2 × 128³ ≈ 4.19 MFLOP |
| 每轮 Vec1 | `vec1S1BaseSize = min(1024/128×8, 128) = 64` 行一次，`realSplitN = 2` | 两次 `SoftmaxFlashV2`，各处理 64 行 × 128 列；状态：64 个 max + 64 个 sum（fp32）各 256 B |
| 每轮 BMM2 | P[128×128] × V_j[128×128]，M=128、N=128、K=128 | V 块 32 KB；≈ 4.19 MFLOP |
| 每轮 Vec2 | `vec2S1BaseSize = 1024/128×8 = 64` 行一次（D=128 > 64），分 2 次 | 每次一次 `Brcb+Mul`、一次 `Add`；末块多一次 `Brcb+Div` |
| 单元收尾 | 第 8 轮 `s2LoopCount == s2LoopLimit` | 写 attentionOut 32 KB、softmaxMax 128 × 4 B = 512 B、softmaxSum 512 B |
| 单元合计 | 8 轮 | ≈ 67 MFLOP；读 K/V 共 8 × 64 KB = 512 KB |
| 单核合计 | ≈ 5.3 个单元 | ≈ 355 MFLOP；读 K/V ≈ 2.7 MB；写 O ≈ 170 KB |
| 全算子 | 256 个单元 | 256 × 67 MFLOP ≈ 17.2 GFLOP = 2 × (2 × 32 × 1024² × 128) |

对比朴素法：每个 (b, q 头) 本来要写一次 1024 × 1024 的 S（2 MB，BF16）再读回来，32 个头就是 128 MB 的额外往返；FlashAttention 把它换成了 8 轮 UB 内的 32 KB 分块。

### 4.5 内存管理与 UB 容量验证

源码在 `ProcessVec1` 里直接用注释标出了三个 buffer 的容量（`:1261-1264`）：`stage1PingBuf // t.a 32k`、`stage1PongBuf // i.a 32k`、`commonTBuf // t.b 32k`——32 KB 恰好是 128 × 128 × 2 B，即一个 BF16 分数块。其余 buffer 的精确分配在 `InitBuffer()`（`:497`）里按 tiling 计算，本文未展开，下表中标注"待确认"的行按公式估算：

| buffer | 用途 | 大小（本例） | 来源 |
|---|---|---|---|
| `stage1PingBuf` | BMM1 结果 / NZ→ND 的临时块 | 32 KB | 源码注释 `:1261` |
| `stage1PongBuf` | BMM1 结果（ND 直接落） | 32 KB | 源码注释 `:1262` |
| `commonTBuf` | softmax 的 tmp | 32 KB | 源码注释 `:1264` |
| `softmaxMaxBuf` / `softmaxSumBuf` / `softmaxExpBuf` | 每行一个 m / ℓ / α | 各 128 × 4 B = 512 B（`softmaxReduceSize=1`） | `:1928-1950`，按 `vec1S1BaseSize × softmaxReduceSize` 索引 |
| `stage1Res[2]` | P 块，BMM2 的 A，乒乓 | 128 × 128 × sizeof(T) 量级，待确认 | `:2146` |
| `mm2Res[2]` / `stage2TBuf` / `vec2Res[2]` | PV 部分和、累加器 | 128 × 128 × sizeof(T) 量级，待确认 | `:2154`、`:2173`、`:2234` |
| 合计 | — | 已知三项 96 KB；全部是否 ≤ 192 KB 需读 `InitBuffer` 逐项核对（待确认） | — |

<div style="border-left:4px solid #f57c00;background:#fff8e1;padding:8px 12px;margin:10px 0;">
<b>注意</b>：本文只核对了源码注释里的三个 32 KB buffer 与三个"每行一个数"的状态 buffer；<code>stage1Res</code>、<code>mm2Res</code>、<code>vec2Res</code> 的精确大小、是否双份乒乓、累加器用 T 还是 fp32，都要以 <code>InitBuffer()</code>（<code>flash_attention_score_s1s2_bn2gs1.h:497</code>）为准。
</div>

## 5. 性能设计

**5.1 Cube / Vector 协同：让两种核同时忙。** 本例每一轮 S2 迭代里，Cube 要做两次 128³ 的 matmul（各 ≈ 4.19 MFLOP），Vector 要做两次 64 × 128 的 softmax 和若干次逐元素的 Mul / Add / Div。如果串行执行，Cube 做 matmul 时 Vector 空闲，Vector 做 softmax 时 Cube 空闲。§4.3(a) 的三级流水把相邻三个 S2 块的四步错开：第 i 块的 BMM1、第 i−1 块的 Vec1 和 BMM2、第 i−2 块的 Vec2 在同一轮循环里发起，Cube 和 Vector 各自总有事做。`MIX_AIC_1_2` 的"1 配 2"也是为此：一个 Cube 核产生的分数块，需要两个 Vector 核才消化得掉。

**5.2 乒乓与双缓冲。** 源码里有两组不同用途的 mod-2 乒乓：

| 索引方式 | 涉及的 buffer | 切换时机 |
|---|---|---|
| `taskId % 2` | `stage1Res`（P 块）、`mm2Res`（PV 部分和）、`softmaxExpBuf`（α） | 相邻两个 **S2 块**之间——BMM2 正在读上一块的 P 时，Vec1 可以往另一半写这一块的 P |
| `multiCoreInnerIdx % 2` | `vec2Res`（累加器 o）、`softmaxSumBuf`（ℓ） | 相邻两个 **工作单元** 之间——在 L1 复用模式下两个配对核交替处理同一个 KV 头的 Q 块，累加器要各自独立 |
| `stage1PingBuf` / `stage1PongBuf` | BMM1 的结果 | 按是否需要 NZ→ND 转换选择（`needNz2Nd`），ND 直接到 pong，NZ 先落 ping 再转 |

**5.3 分块大小的取舍。** `s1BasicBlock` 从 64 放大到 128 的条件（§3.3）说明设计者在"并行度"和"循环开销"之间取舍：工作单元够多时用大块，让 Cube 每次迭代做满 128×128×128；工作单元不够时用小块，把行数切给更多核。`s2BasicBlock` 固定不超过 128，因为 softmax 的状态与分数块都要常驻 UB（§4.5）。`CalcNRatio` 的 `nRatio = 8` 和 `GetBufferNum` 里的 `HIGH_PERF_BUFFER_NUM`（`general.cpp:3174-3177`）进一步控制 UB 里同时放几组 K/V 块。

**5.4 L1 复用。** `Process()` 的 `if constexpr (enableL1Reuse)` 分支（`:774-901`）把相邻两个核配成一对（`l1ReuseBlockMod2 = blockIdx % 2`，`:775`），让它们交替处理同一个 (b, KV 头) 下相邻的 Q 块：同一份 K/V 块进 L1 后被两个核的 Q 块先后使用，K/V 的 L2→L1 搬运量减半。代价是两个核必须严格配对推进，所以多了 `needFakePair`（Q 块数为奇数时补一个空循环）、`lastNotPair` 等配对逻辑。

**5.5 sparse 省掉无效迭代。** `GetS1LoopRange` / `GetS2LoopRange`（`:652`、`:700`）在 causal / band 等 sparse 模式下，按当前 Q 块的位置收窄 `s2StartIdx` / `s2EndIdx`，让第 j 个 Q 块只循环到它真正需要看的 KV 范围。本例非 sparse，每块都是完整的 8 轮。

## 6. 调用与测试

aclnn 两段式接口（`docs/aclnnFlashAttentionScore.md:31-62`）：先 `GetWorkspaceSize` 拿 workspace 和执行器，再执行。

```cpp
// docs/aclnnFlashAttentionScore.md:31-62（有删节）
aclnnStatus aclnnFlashAttentionScoreGetWorkspaceSize(
  const aclTensor   *query, const aclTensor *key, const aclTensor *value,
  const aclTensor   *realShiftOptional, const aclTensor *dropMaskOptional,
  const aclTensor   *paddingMaskOptional, const aclTensor *attenMaskOptional,
  const aclIntArray *prefixOptional,
  double             scaleValue, double keepProb, int64_t preTokens, int64_t nextTokens,
  int64_t            headNum, char *inputLayout, int64_t innerPrecise, int64_t sparseMode,
  const aclTensor   *softmaxMaxOut, const aclTensor *softmaxSumOut,
  const aclTensor   *softmaxOutOut, const aclTensor *attentionOutOut,
  uint64_t          *workspaceSize, aclOpExecutor **executor)

aclnnStatus aclnnFlashAttentionScore(
  void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, const aclrtStream stream)
```

四个输出张量按签名顺序是 `softmaxMax`、`softmaxSum`、`softmaxOut`、`attentionOut`；前两个是反向必需的"每行一个数"，`attentionOut` 是主输出，`softmaxOut`（完整注意力矩阵）的启用条件本文未读到（待确认）。`headNum` 对应 q 的头数 N2，GQA 的 N1 由 k 的 shape 推出。调用样例为 `examples/test_aclnn_flash_attention_score.cpp`（`README.md:196`，非 TND 场景）。

UT 组织（只列目录，未读内容）：`tests/ut/op_api/test_aclnn_flash_attention_score.cpp` 与 `test_aclnn_flash_attention_score_v4.cpp` 做 aclnn 层精度测试；`tests/ut/op_host/arch32/`、`tests/ut/op_host/arch35/` 按 arch 分目录做 tiling 测试；`tests/ut/op_host/test_flash_attention_score_infershape.cpp` 测 shape 推导。

## 7. 面试与工作中怎么讲这个算子

**Q1：FlashAttention 到底省了什么？**
省的是 $S_1 \times S_2$ 分数矩阵在显存里的往返。朴素法每个头要写 1024 × 1024 的 S 再读回（本例 BF16 2 MB，32 个头 64 MB）；FlashAttention 任何时刻只在 UB 里放一个 128 × 128 的块（32 KB），外加每行一个 max、一个 sum、一行累加器。计算量没变（17.2 GFLOP），变的是访存。

**Q2：online softmax 的重缩放因子 α 是干什么的？**
新块的最大值可能比历史最大值大，之前所有 exp(s − m_old) 都要改写成 exp(s − m_new) = exp(s − m_old) × exp(m_old − m_new)。与其回头改历史，不如在累加时给历史和乘一次 α = exp(m_old − m_new)。源码里 `SoftmaxFlashV2` 的 `isUpdate=true` 分支算出 α 写进 `softmaxExpBuf`，`Bmm2ResultMul` 用 `Brcb + Mul` 把它广播到整行后乘到累加器上，然后 `Add` 加上新块的 P·V；最后一块再 `Bmm2ResultDiv` 除以 sum。

**Q3：昇腾上 QK^T 和 softmax 在不同的核，怎么衔接？**
靠 `KERNEL_TYPE_MIX_AIC_1_2` 把 1 个 Cube 核和 2 个 Vector 核绑成一个 block，中间数据不出 UB：BMM1 结果落 UB → `ProcessVec1` 就地 softmax → P 留在 UB 作为 BMM2 的 A 矩阵（`SetTensorA(stage1Res[...])`）→ BMM2 结果再落 UB → `ProcessVec2` 累加。相邻三个 S2 块用 `extraInfo[3]` 错开成三级流水，Cube 和 Vector 同时工作；同步靠 `MTE3_MTE2` 等硬件事件，而不是全局 barrier。

**Q4：GQA 在 tiling 和 kernel 里怎么体现？**
工作单元按 B × N1 × G × S1 块展平（`ComputeAxisIdx`），`n2oIdx` 是 KV 头索引、`goIdx` 是组内 q 头索引；q 的偏移用 `n2oIdx × G + goIdx` 定位到具体 q 头，k / v 的偏移只用 `n2oIdx`——同一组 G 个 q 头共享一份 K/V。本例 N1 = 8、G = 4，工作单元 256 个。

**Q5：反向 `flash_attention_score_grad` 是怎么接上的？**
前向刻意输出了 `softmaxMax` 和 `softmaxSum`（每行一个数），反向就不必保存 S：重新分块算 QK^T 后用 $P = \exp(S - m) / \ell$ 逐块重建 P，再按 $dV = P^{\top} dO$、$dP = dO \, V^{\top}$、$dS = P \odot (dP - \mathrm{rowsum}(dP \odot P))$、$dQ = dS \, K$、$dK = dS^{\top} Q$ 分块累加，整体沿用同样的 Cube / Vector 接力和多核切分。本文未读反向源码，以上是算法层面的概述，具体 tiling 差异待确认。

<div style="border-left:4px solid #43a047;background:#f1f8e9;padding:8px 12px;margin:10px 0;">
<b>一句话总结</b>：FlashAttention 用"每行三个滚动量 + 重缩放"换掉了 S×S 的中间矩阵；昇腾的实现再用"1 个 Cube 配 2 个 Vector、P 矩阵常驻 UB、三级流水"把这套递推跑满两种核。读懂 <code>Process()</code> 的 40 行循环，就读懂了这个算子的骨架。
</div>

## 8. 参考资料

- 源码：`attention/flash_attention_score/` 下 `README.md`、`docs/aclnnFlashAttentionScore.md`、`op_host/flash_attention_score_tiling.cpp`、`op_host/arch32/flash_attention_score_tiling_general.cpp`、`op_kernel/flash_attention_score.cpp`、`op_kernel/arch32/flash_attention_score_tiling.h`、`op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h`
- 系列文章：第 01 篇 RoPE（位置编码如何喂给本算子的 `queryRope` / `keyRope` 入口）、第 05 篇 GroupedMatMul（另一种"Cube 为主"的多核负载均衡对照）
- FlashAttention 原始论文：Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*（online softmax 递推的出处）

<!-- 事实核对记录
以下断言均在源码中 grep / read 回查过（路径相对仓库根目录 attention/flash_attention_score/）：
1. KERNEL_TASK_MIX_AIC_1_2：op_kernel/flash_attention_score.cpp:379 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);`
2. tiling 入口与 arch 分发：op_host/flash_attention_score_tiling.cpp:345 `TilingFlashAttentionScore`，:370 `TilingRegistryArch::GetInstance().DoTilingImpl(context)`，:400 `.TilingInputsDataDependency({7, 8, 9, 10, 11})`
3. 空输入预留 100MB workspace：op_host/flash_attention_score_tiling.cpp:339 `workspaces[0] = VALUE_100 * VALUE_1024 * VALUE_1024;`，:332 `SetTilingKey(FA_EMPTY_TILING_KEY)`
4. S1/S2 分块规则：op_host/arch32/flash_attention_score_tiling_general.cpp:3181 `s1BasicBlock = std::min(64L, alignedS1);`，:3184 `s1BasicBlock = std::min(128L, alignedS1);`，:3186 `s2BasicBlock = std::min(128L, alignedS2);`，:3194 `nRatio = 8L;`
5. Device 侧 CoreParams 字段：op_kernel/arch32/flash_attention_score_tiling.h:993 `s1BaseSize`，:995 `s1OuterSize`，:999 `s2BaseSize`，:1001 `s2OuterSize`，:1014 `nRatio`
6. 多核索引分解：op_kernel/arch32/flash_attention_score_s1s2_bn2gs1.h:988-991 `boIdx / n2oIdx / goIdx / s1oIdx` 四行；:773 `multiCoreInnerOffset = this->blockIdx * ...splitFactorSize`；:381 `this->blockIdx = GetBlockIdx() * 2;`
7. S2 循环次数：flash_attention_score_s1s2_bn2gs1.h:922 `s2LoopLimit = CeilDiv(this->s2EndIdx - this->s2StartIdx, s2BaseNratioSize) - 1;`
8. QK^T 的 M/N/K：flash_attention_score_s1s2_bn2gs1.h:1217 `bmm1.SetTensorB(this->keyGm[kCoreOffset], true);`，:1218 `bmm1.SetTail(extraInfo.s1RealSize, extraInfo.s2RealSize, dSize);`
9. PV 的 M/N/K：flash_attention_score_s1s2_bn2gs1.h:2146 `bmm2.SetTensorA(this->stage1Res[extraInfo.taskIdMod2]);`，:2148 `bmm2.SetTail(extraInfo.s1RealSize, this->d2Size, extraInfo.s2RealSize);`
10. online softmax：flash_attention_score_s1s2_bn2gs1.h:1963 `SoftmaxFlashV2<T, false, true, ...>`（首块），:1999 `SoftmaxFlashV2<T, true, true, ...>`（后续块）；:2241 `Bmm2ResultMul`，:2243 `Add(bmm2ResUb, bmm2ResUb, stage2BufTensor, ...)`，:2247 `Bmm2ResultDiv`
11. UB 注释容量：flash_attention_score_s1s2_bn2gs1.h:1261-1264 `stage1PingBuf // t.a 32k`、`stage1PongBuf // i.a 32k`、`commonTBuf // t.b 32k`
12. Vec1/Vec2 分行：flash_attention_score_s1s2_bn2gs1.h:1064 `vec1S1BaseSize = Min(1024 / extraInfo.s2AlignedSize * 8, extraInfo.s1RealSize)`，:1068 `vec2S1BaseSize = 1024 / dSizeAlign16 * 8`
13. 接口签名与 layout：docs/aclnnFlashAttentionScore.md:31 `aclnnFlashAttentionScoreGetWorkspaceSize(`，:57 `aclnnStatus aclnnFlashAttentionScore(`，:97 `[BNSD]、[BSND]、[BSH]、[SBH]`；README.md:182 约束说明、:183-186 B/N/S/D 范围、:196 "非TND场景"
14. 测试目录：tests/ut/op_api/test_aclnn_flash_attention_score.cpp、tests/ut/op_api/test_aclnn_flash_attention_score_v4.cpp、tests/ut/op_host/arch32、tests/ut/op_host/arch35、tests/ut/op_host/test_flash_attention_score_infershape.cpp

未确认项（文中已标"待确认"）：
- splitFactorSize 在 Host 侧的取整算式（未读 general.cpp 对应段）
- 13 字段 TilingKey 与 20 个 kernel 模板参数的逐项映射
- InitBuffer()（s1s2_bn2gs1.h:497）中 stage1Res / mm2Res / vec2Res 的精确大小与 dtype
- 正常路径 workspace 大小的算式
- softmaxOut 输出的启用条件；numKeyValueHeads 是否为 V2 接口参数
- nRatio 的精确语义；反向 flash_attention_score_grad 的 tiling 细节（未读源码）
- README 产品支持表（HTML 表格，未细读）
-->
