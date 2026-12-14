---
title: ops-transformer 算子精读（05）：GroupedMatMul——MoE 专家计算的分组矩阵乘与负载均衡
date: 2026-12-14 12:30:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, MoE, GroupedMatMul, Cube]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）阅读源码整理。所有代码片段均直接摘自仓库，文中的文件路径相对于仓库根目录 `gmm/grouped_matmul/`。本文按"主路径"精读：非量化、`groupType=0`（M 轴分组）、单 x / 单 weight / 单 y、BF16、A3（Atlas A3）平台。

## 0. 为什么讲这个算子（岗位视角）

MoE（Mixture of Experts）模型的推理流程里，路由（routing）决定"每个 token 去哪几个专家"，而真正吃掉算力的是后面那一步：**把分好组的 token 分别和各自专家的权重做矩阵乘**。8 个专家就是 8 次尺寸不同的 MatMul，如果用 8 次 kernel 启动去做，每次的 M 只有几十到几百行，Cube 利用率极低。`GroupedMatMul`（下文简称 GMM）要解决的就是"**一次 kernel 调度，完成 g 组尺寸不同的 MatMul**"。

| 岗位 JD 关键词 | 本算子对应的技术点 | 本文对应章节 |
|---|---|---|
| Cube / 矩阵乘 / MatMul 高阶 API | `matmul_tiling::MultiCoreMatmulTiling`、`mm.SetSingleShape` / `IterateAll` | §3.3、§4.3 |
| 多核并行 / 负载均衡 | 跨组的"基本块轮询"调度：`curBlock += coreNum`、`count = curCount % coreNum` | §4.3、§5.1 |
| Tiling 设计 / L0 / L1 分块 | `baseM/baseN/baseK` 由 L0A/L0B/L0C 容量反推；`stepKa/stepKb` 由 L1 容量反推 | §3.3、§4.5 |
| 动态 shape / 变长输入 | `groupList` 是 Device 侧张量，Host 侧 tiling 不知道每组的 M | §1.2、§4.3 |
| L2 cache 优化 | 对角线分核策略、`SetL2CacheHint(CACHE_MODE_DISABLE)` | §5.2、§5.3 |
| MoE / 大模型推理 | 与 `moe_init_routing`（第 04 篇）、量化版 GMM（第 09 篇）的衔接 | §1.4 |

## 1. 算子是什么

### 1.1 基本信息

| 项 | 内容 |
|---|---|
| 算子名 | `GroupedMatmul`（接口 `aclnnGroupedMatmulV5`，目录 `gmm/grouped_matmul`） |
| 类别 | 分组矩阵乘（Grouped MatMul，GMM），MoE 专家计算核心 |
| 数学 | $y_i = x_i \times weight_i + bias_i$，$i = 1 \ldots g$ |
| 分组方式 | `groupType=-1` 不分组（多多多）；`0` 沿 M 轴分组（本文主线）；`2` 沿 K 轴分组（反向求 weight 梯度） |
| 支持的 dtype（A2/A3 非量化） | x / weight / y：FLOAT16、BFLOAT16、FLOAT；bias：FLOAT16 / FLOAT / 空 |
| weight 格式 | ND 或 NZ |
| 芯片 | Ascend 950PR/950DT、Atlas A2 训练/推理、Atlas A3 训练/推理、Atlas 推理系列；不支持 Atlas 200I/500 A2 和 Atlas 训练系列（310P 只支持 FP16 + NZ 权重） |
| 场景 | 非量化（纯 Cube）、伪量化 A16W8 / A16W4 / A8W4、全量化 A8W8 / A4W4（后两类见第 09 篇） |

来源：`README.md`"功能说明 / 参数说明 / 约束说明"，`docs/aclnnGroupedMatmulV5.md`"场景分类"。

### 1.2 数学定义与输入语义

GMM 计算的是一组共享 K、N 但 M 各不相同的矩阵乘：

$$ y_i[m_i, n] = x_i[m_i, k] \times w_i[k, n] + b_i[n], \quad i = 1 \ldots g $$

它与普通 `BatchMatMul` 的区别只有一点，但这一点决定了整个实现：**BatchMatMul 要求每组的 M 相同（shape 是 `[b, m, k]`），而 GMM 的 $m_i$ 各不相同**——有的专家分到 96 个 token，有的分到 160 个。在 `groupType=0`、单单单场景下，接口把 g 组数据紧凑地拼成三个张量：

| 参数 | shape | 说明 |
|---|---|---|
| `x` | `[M_total, K]` | 所有组的 token 沿 M 轴**首尾相接**；第 i 组占 `[offset_i, offset_i + m_i)` 行 |
| `weight` | `[g, K, N]` 或 `[g, N, K]` | 第 i 个专家的权重；不转置时是 `[g, K, N]`，转置时是 `[g, N, K]`（由 stride 判断） |
| `biasOptional` | `[g, N]` | 可选 |
| `groupListOptional` | `[g]`，INT64 | **描述每组的 M 怎么切**，是 Device 侧张量 |
| `out` | `[M_total, N]` | 与 x 行对齐 |

`groupListOptional` 是整个算子的"灵魂参数"。它由属性 `groupListType` 决定语义（接口文档 `aclnnGroupedMatmulV5.md`"公共约束"）：

| `groupListType` | 语义 | 示例（M=789，E=9，专家 0/2/5 各处理 123/333/333 个 token） |
|---|---|---|
| 0 | **cumsum（累积和）**：非负单调非递减，`groupList[i]` 是前 i+1 组的 token 总数 | `[123, 123, 456, 456, 456, 789, 789, 789, 789]` |
| 1 | **count（每组大小）**：非负数列，`groupList[i]` 是第 i 组的 token 数 | `[123, 0, 333, 0, 0, 333, 0, 0, 0]` |
| 2 | **`[g, 2]` 的 `[groupIdx, groupSize]` 对**，非零组前移，适合大量专家为空的场景 | `[[0,123],[2,333],[5,333],[1,0],...]` |

count 形式更直观（routing 算出来的就是每组多少个 token），cumsum 形式则省掉了 Device 侧的一次前缀和。两种形式在 kernel 里只差一行（见 §4.3 的 `GetSplitValueFromGroupList`）。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：<code>groupList</code> 是一个 <b>Device 侧张量</b>，不是 Host 侧属性。这意味着 <b>Host 侧 tiling 时并不知道每组的 M 是多少</b>——tiling 只能按"总 M"和"N、K"来算基本块大小，真正的分组切分要等到 kernel 跑起来、从 GM 读到 <code>groupList</code> 之后才能确定。这是 GMM 与普通 MatMul 在 tiling 上的根本差异。
</div>

### 1.3 贯穿全文的 shape 例子

后文所有 tiling、分核、搬运的字节数都用这一组数字：

- 8 个专家（`num_groups = g = 8`），每个专家分到的 token 数分别为 **96, 128, 160, 128, 96, 160, 128, 128**，合计 **1024** 个 token
- `K = 1024`（hidden size），`N = 4096`（FFN intermediate）
- dtype：BF16（2 字节），带 bias，weight 不转置，`groupListType = 0`（cumsum）

<div style="display:flex;gap:4px;align-items:stretch;margin:8px 0;flex-wrap:wrap;">
  <span style="background:#e8f5e9;padding:6px 10px;border-radius:4px;flex:0 0 96px;"><b>专家 0</b><br>M = 96</span>
  <span style="background:#e3f2fd;padding:6px 10px;border-radius:4px;flex:0 0 96px;"><b>专家 1</b><br>M = 128</span>
  <span style="background:#fff3e0;padding:6px 10px;border-radius:4px;flex:0 0 96px;"><b>专家 2</b><br>M = 160</span>
  <span style="background:#e3f2fd;padding:6px 10px;border-radius:4px;flex:0 0 96px;"><b>专家 3</b><br>M = 128</span>
  <span style="background:#e8f5e9;padding:6px 10px;border-radius:4px;flex:0 0 96px;"><b>专家 4</b><br>M = 96</span>
  <span style="background:#fff3e0;padding:6px 10px;border-radius:4px;flex:0 0 96px;"><b>专家 5</b><br>M = 160</span>
  <span style="background:#e3f2fd;padding:6px 10px;border-radius:4px;flex:0 0 96px;"><b>专家 6</b><br>M = 128</span>
  <span style="background:#e3f2fd;padding:6px 10px;border-radius:4px;flex:0 0 96px;"><b>专家 7</b><br>M = 128</span>
</div>

对应的张量与字节数：

| 张量 | shape | 字节数 |
|---|---|---|
| `x` | `[1024, 1024]` | 1024 × 1024 × 2 = **2 MB** |
| `weight` | `[8, 1024, 4096]` | 8 × 1024 × 4096 × 2 = **64 MB** |
| `bias` | `[8, 4096]` | 8 × 4096 × 2 = **64 KB** |
| `groupList`（cumsum） | `[8]` = `[96, 224, 384, 512, 608, 768, 896, 1024]` | 64 B |
| `out` | `[1024, 4096]` | 1024 × 4096 × 2 = **8 MB** |

计算量：每个 token 做 K×N 次乘加，合计 1024 × 1024 × 4096 × 2 ≈ **8.6 GFLOP**。注意 weight 是 x 的 32 倍——GMM 是典型的"权重访存受限"算子，这也是后文 L2 cache 策略的出发点。

### 1.4 在 MoE 流水线中的位置：与第 04 篇、第 09 篇的衔接

**与第 04 篇（MoE 路由）的衔接**：GMM 的输入 `x [M_total, K]` 和 `groupList` 正是路由算子（`moe_init_routing` / `moe_token_permute` 一族）的输出。路由算子先对每个 token 做 top-k，得到 `expertIdx`，然后按目标专家把 token **重排（permute）**成一个紧凑的张量——同一专家的 token 连续存放——同时输出每个专家分到的 token 数。这个"重排后的 token 张量"就是本文的 `x`，"每专家 token 数"就是 `groupList`（count 形式；如果路由算子顺手做了前缀和，就是 cumsum 形式）。换句话说，路由算子负责"把数据摆成 GMM 想要的样子"，GMM 只认 `[M_total, K] + groupList`，不关心 token 原本属于哪个位置；算完之后还需要一个逆重排（`moe_token_unpermute` / `moe_finalize_routing`）把结果按 top-k 权重加回原位置。读第 04 篇时可以反过来核对：它的输出 shape 约束，正是本文 §1.2 的输入约束。

**与第 09 篇（量化版本）的衔接**：本文讲的是非量化主路径——x、weight 都是 BF16，kernel 是纯 Cube（`GROUPED_MATMUL_CUBE_ONLY`），Vector 核在入口处直接 `return`。当 weight 换成 INT8（A16W8 伪量化）或 x、weight 都是 INT8（A8W8 全量化）时，Host 侧会走另一套 tiling（`GMMSetUbDivideBlkQuant` / `GMMSetUbDivideBlkAntiquant`），TilingKey 中的 `AIV_AIC_RATIO` 变成 1:1 或 1:2，kernel 变成 Cube + Vector 协同：Cube 算出 INT32 中间结果，Vector 侧做反量化、乘 scale、加 bias、再 cast 回 BF16。此时 UB 的分配（设计文档给的例子是 28 份 × 6 KB = 168 KB）和 workspace 的使用（`SetWorkspscesPerTokenQuant`）都成为新的设计重点。本文 §2.3 的 TilingKey 编码和 §4.1 的分发树已经为那条路径留好了位置。

## 2. 工程结构

### 2.1 目录结构（只列主路径关键文件）

```text
gmm/grouped_matmul/
├── op_host/
│   ├── grouped_matmul_def.cpp                   # 算子定义：输入/输出/属性/dtype/格式，按 SoC 分别注册
│   ├── grouped_matmul_infershape.cpp            # 形状推导（1791 行，含各种 tensor 组合的检查）
│   ├── grouped_matmul_host_util.h               # 常量：BEST_BASEN=256、MAX_BASEM=256、SYS_WORKSPACE_SIZE 等
│   ├── op_tiling/grouped_matmul_tiling.h        # TilingData 结构：GMMBaseParams / GMMArray / GMMTilingData
│   ├── op_tiling/grouped_matmul_tiling.cpp      # Tiling 主逻辑（2139 行）：CalMMTiling / GMMSetMMTiling / RunFusionKernelTiling
│   └── op_api/aclnn_grouped_matmul_v5.h         # aclnn V5 两段式接口
├── op_kernel/
│   ├── grouped_matmul.cpp                       # kernel 入口：模板化 __global__ 函数，按 TilingKey 的 constexpr 分发
│   ├── grouped_matmul_tiling_key.h              # TilingKey 的模板参数定义（dtype / 转置 / AIV_AIC_RATIO 等）
│   ├── grouped_matmul.h                         # ★ 主 kernel：GMMProcess（分组+调度）与 GMMCompute（单块 MatMul）
│   ├── grouped_matmul_utils.h                   # GetSplitValueFromGroupList、Ceil、GetTensorAddr 等工具
│   ├── grouped_matmul_antiquant*.h              # 伪量化路径（第 09 篇）
│   ├── grouped_matmul_quant_mixcore.h           # 全量化 Cube-Vector 协同路径（第 09 篇）
│   └── arch35/...                               # Ascend 950 专属实现
├── docs/
│   ├── aclnnGroupedMatmulV5.md                  # 接口文档（1191 行）
│   └── GroupedMatmul算子设计介绍.md             # 设计文档：UB 分配、基本块分核、对角线分核
├── examples/test_aclnn_grouped_matmul.cpp       # 端到端调用示例
└── tests/ut/{op_host,op_kernel}/...             # UT：tiling 断言 + kernel golden 比对
```

整个目录约 38k 行，但主路径只有 `grouped_matmul_tiling.cpp` 的 `RunFusionKernelTiling` 一条链、`grouped_matmul.h` 一个头文件。其余是量化、950、各种 tensor 组合的变体。

### 2.2 调用链路

```mermaid
flowchart TD
    A["用户代码 examples/test_aclnn_grouped_matmul.cpp"] --> B["aclnnGroupedMatmulV5GetWorkspaceSize"]
    B --> C["op_host/op_api 校验 dtype/shape 组合"]
    C --> D["Infershape: out = x 的 M 行 × weight 的 N 列"]
    D --> E["TilingPrepare: 读取平台 aicNum / L0A / L0B / L0C / L1 / UB"]
    E --> F["RunFusionKernelTiling"]
    F --> F1["Init: 解析 groupType / 转置 / groupListType, 填 mList/kList/nList"]
    F1 --> F2["CalMMTiling: baseN=256, baseK 由 L0B 反推, baseM 由 L0A/L0C 反推"]
    F2 --> F3["GMMSetMMTiling: MultiCoreMatmulTiling.GetTiling + stepKa/stepKb 由 L1 反推"]
    F3 --> F4["GMMSetTplTilingKey + SetBlockDim(usedCoreNum)"]
    F4 --> G["框架: SetBlockDim 启动 24 个 AIC, TilingData 随参数下发"]
    G --> H["op_kernel/grouped_matmul.cpp: 模板入口"]
    H --> I["GMM_CUBE_IMP: AIV 直接 return, mm.Init"]
    I --> J["GMMProcess.Init / Process"]
    J --> K["GMMCompute.MMCompute: 每个基本块一次 IterateAll"]
    K --> L["AI Core: GM → L1 → L0A/L0B → L0C → GM"]
```

与第 01 篇 RoPE 相比，链路的骨架一样（aclnn → tiling → kernel），但有两处不同：① TilingKey 不是手写的 `TILING_KEY_IS(1011)` 整数，而是 `ASCENDC_TPL_*` 宏生成的**模板参数**（见 §2.3）；② kernel 内部多了一层 `GMMProcess → GMMCompute` 的分工：前者管"哪个核做哪一块"，后者管"一块怎么算"。

### 2.3 Host 与 Device 的契约：TilingData + TilingKey

**TilingData** 定义在 `op_host/op_tiling/grouped_matmul_tiling.h`，由三段组成：

```cpp
// op_host/op_tiling/grouped_matmul_tiling.h
BEGIN_TILING_DATA_DEF(GMMBaseParams)
TILING_DATA_FIELD_DEF(uint32_t, groupNum);      // 专家数 g
TILING_DATA_FIELD_DEF(uint32_t, coreNum);       // 实际使用的 Cube 核数
TILING_DATA_FIELD_DEF(uint32_t, activeType);    // 激活函数类型（非量化恒为 0）
TILING_DATA_FIELD_DEF(uint32_t, ubBaseK);       // Vector 侧 UB 分块（量化路径用）
TILING_DATA_FIELD_DEF(uint32_t, ubBaseN);
TILING_DATA_FIELD_DEF(uint32_t, singleWeight);  // 1 = weight 是单 tensor（[g,K,N]），0 = 多 tensor
TILING_DATA_FIELD_DEF(uint32_t, singleX);
TILING_DATA_FIELD_DEF(uint32_t, singleY);
TILING_DATA_FIELD_DEF(int32_t, groupType);      // -1 / 0 / 2
TILING_DATA_FIELD_DEF(uint32_t, singleN);       // 非顺序写时的 singleN，默认 0
TILING_DATA_FIELD_DEF(uint32_t, groupListType); // 0 cumsum / 1 count / 2 sparse
TILING_DATA_FIELD_DEF(uint32_t, m);             // 总 M
TILING_DATA_FIELD_DEF(uint32_t, hasBias);
TILING_DATA_FIELD_DEF(uint64_t, workspaceSize);
// ... 省略 A8W4 MSD 专用字段 ...
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(GMMArray)
TILING_DATA_FIELD_DEF_ARR(int32_t, 128, mList); // 128 = MAX_TENSOR_CONT
TILING_DATA_FIELD_DEF_ARR(int32_t, 128, kList);
TILING_DATA_FIELD_DEF_ARR(int32_t, 128, nList);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(GMMTilingData)
TILING_DATA_FIELD_DEF_STRUCT(GMMBaseParams, gmmBaseParams);
TILING_DATA_FIELD_DEF_STRUCT(GMMArray, gmmArray);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mmTilingData);   // MatMul 高阶 API 的 tiling
END_TILING_DATA_DEF;
```

三个部分各管一件事：`GMMBaseParams` 是 GMM 自己的调度参数；`GMMArray` 是每组 M/K/N 的数组（**只在多 tensor 时才逐组不同**，单单单场景只有 `kList[0]`、`nList[0]` 有意义，`mList[0]` 被填成 -1——每组的 M 要到 Device 侧从 groupList 读）；`TCubeTiling` 是 CANN MatMul 高阶 API 的标准 tiling 结构，`mm.Init(&mmTilingData_, &tPipe)` 直接消费它。

**TilingKey** 在 `GMMSetTplTilingKey` 里生成：

```cpp
// op_host/op_tiling/grouped_matmul_tiling.cpp
const uint64_t tilingKey = GET_TPL_TILING_KEY(GetTplDataType(xDType_),
                                              GetTplDataType(weightDtype_),
                                              GetTplDataType(yDtype_),
                                              transposeX_? 1UL : 0UL,
                                              transposeWeight_? 1UL : 0UL,
                                              groupListType_,
                                              isStaticTilingApi,
                                              a8w4KernelTemplate,
                                              a16w8KernelTemplate,
                                              aivAicRatio,
                                              isEnableFixedAxis);
context->SetTilingKey(tilingKey);
```

它把 11 个维度编码进一个整数：x / weight / y 三个 dtype、x / weight 是否转置、groupListType、是否静态 tiling API、A8W4 / A16W8 模板、**AIV:AIC 配比**、是否定轴。其中 `aivAicRatio` 决定了核的类型：

| `aivAicRatio` | 含义 | 触发条件（`GMMSetTplTilingKey`） |
|---|---|---|
| `GROUPED_MATMUL_CUBE_ONLY`（0） | 纯 Cube，`MIX_AIC_1_0` | 非量化且 x 不转置、x 与 weight 同 dtype（FP16/BF16/FP32） |
| `GROUPED_MATMUL_AIV_AIC_RATIO_1`（1） | 1 AIV : 1 AIC，`MIX_AIC_1_1` | x 转置（切 K 场景）、或量化路径 |
| `GROUPED_MATMUL_AIV_AIC_RATIO_2`（2） | 2 AIV : 1 AIC，`MIX_AIC_1_2` | A4W4 或伪量化性能模式 |

本文的例子（BF16，不转置）落在第一行：**纯 Cube**。Device 侧对应 `op_kernel/grouped_matmul_tiling_key.h` 里的 `SET_GMM_NO_QUANT_TPL_ARGS(ASCENDC_TPL_MIX_AIC_1_0, GMM_TPL_BF16, 0, 0, GROUPED_MATMUL_CUBE_ONLY)`，编译器会为这组模板参数实例化一个独立的 kernel。

## 3. Host 侧：Tiling 设计

### 3.1 算子定义（`grouped_matmul_def.cpp` 节选）

```cpp
// op_host/grouped_matmul_def.cpp
this->Input("x")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8, /* ... 按场景逐组注册 ... */})
    .Format({ge::FORMAT_ND, /* ... */})
    /* ... */;
this->Input("weight")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8, /* ... */})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_NZ, /* ... */})
    /* ... */;
// ... biasOptional / scaleOptional / groupListOptional / ... / out ...
this->Attr("splitItem").AttrType(REQUIRED).Int(3);      // 0/1 输出多 tensor；2/3 输出单 tensor
this->Attr("groupType").AttrType(REQUIRED).Int(0);      // -1 / 0 / 2
this->Attr("groupListType").AttrType(OPTIONAL).Int(0);  // 0 cumsum / 1 count / 2 sparse
this->Attr("actType").AttrType(OPTIONAL).Int(0);
```

`splitItem` 与 `groupType` 的组合决定了 x / weight / y 是"单"还是"多"：`splitItem=3` 表示 y 是单 tensor，`groupType=0` 下 weight 第 0 维就是 g。`groupListOptional` 在 def 层只是 `DT_INT64` 的一维张量，它的语义完全由 `groupListType` 解释。

### 3.2 Tiling 模板划分表

GMM 没有用 RoPE 那种 `REGISTER_OPS_TILING_TEMPLATE` 注册表，而是一个 `GMMTiling` 类内部分流。按本文的维度梳理：

| 触发条件 | Host 入口 | Device 模板（`aivAicRatio`） | kernel 实现类 |
|---|---|---|---|
| 非量化，x 不转置，FP16/BF16/FP32 | `RunFusionKernelTiling` → `CalMMTiling` | `CUBE_ONLY`（MIX_AIC_1_0） | `GMMProcess` + `GMMCompute`（**本文**） |
| 非量化，weight 转置 | 同上，`transposeWeight_=true` | `CUBE_ONLY` | 同上，`mm.SetTensorB(…, true)` |
| 非量化，x 转置（切 K，反向） | 同上，`groupType=2` | `AIV_AIC_RATIO_1` | `GMMProcess` + `EmptyTensorCompute`（AIV 侧清零） |
| A16W8 伪量化（weight INT8） | `RunFusionKernelTiling` + `GMMSetUbDivideBlkAntiquant` | `AIV_AIC_RATIO_1` | `GMMAntiquantComputeNorm`（第 09 篇） |
| A8W8 全量化 | 同上 + `GMMSetUbDivideBlkQuant`，`FindBestSingleN` | `CUBE_ONLY` 或 `RATIO_1/2` | `GMMQuantMixCoreCompute` / `GMM_CUBE_IMP`（第 09 篇） |
| A8W4 autotiling | `A8W4Tiling`（独立入口） | — | `GMMA4W8AutotilingCompute`（第 09 篇） |
| Ascend 950 | `op_tiling/arch35/*` | — | `op_kernel/arch35/*`（本文不讲） |

### 3.3 用 §1.3 的 shape 算一遍 tiling

**第一步：解析 shape**（`SplitMSingleXSingleWeightSingleY`）：

```cpp
// op_host/op_tiling/grouped_matmul_tiling.cpp
ge::graphStatus GMMTiling::SplitMSingleXSingleWeightSingleY(const gert::Shape &xShape, const gert::Shape &wShape) {
  groupNum_ = static_cast<int32_t>(wShape.GetDim(0));           // g = weight.shape[0]
  int64_t m = GMMGetBS(xShape);                                  // 总 M = x.shape[0]
  int64_t k = xShape.GetDim(xKDim_);                             // K = x.shape[-1]
  int64_t n = wShape.GetDim(weightNDim_) * static_cast<int64_t>(nzFactor_);  // N
  kList_[0] = static_cast<int32_t>(k);  // if split M axis, the K axis values of x tensorList are all the same.
  nList_[0] = static_cast<int32_t>(n);
  mList_[0] = -1;                                                // 每组 M 由 Device 侧 groupList 决定
  maxM_ = m;  maxK_ = k;  maxN_ = n;
  totalM_ = static_cast<uint32_t>(m);
  // ...
}
```

代入：`groupNum=8`，`m=1024`，`k=1024`，`n=4096`。

**第二步：算 baseN / baseK / baseM**（`CalMMTiling`）。平台参数取 UT 里 mock 的 A3 值（`tests/ut/op_host/test_grouped_matmu_tiling.cpp`）：`aicNum=24`，`L0A=L0B=64 KB`，`L0C=128 KB`，`L1=512 KB`，`UB=192 KB`。

```cpp
// op_host/op_tiling/grouped_matmul_tiling.cpp（CalMMTiling，非量化分支）
baseN_ = BEST_BASEN;                                    // 256
// according to the double buffer enabled L0B, compute baseK
baseK_ = static_cast<int32_t>((compileInfoPtr->l0BSize / DOUBLE_BUFFER_L0A_L0B) /
                             (static_cast<uint32_t>(baseN_) * mmDataTypeSize_));
baseK_ = static_cast<int32_t>(SixteenAlign(static_cast<int64_t>(baseK_)));
// according to the double buffer enabled L0A/L0C, compute baseM(cube)
uint32_t maxBaseM = static_cast<uint32_t>(compileInfoPtr->l0CSize /
                                          (static_cast<uint32_t>(baseN_) * FP32_DATATYPE_SIZE));
baseM_ = std::min<uint32_t>((compileInfoPtr->l0ASize / DOUBLE_BUFFER_L0A_L0B) /
                           (static_cast<uint32_t>(baseK_) * mmDataTypeSize_), maxBaseM);
baseM_ = baseM_ > maxM_ ? SixteenAlign(maxM_, true) : SixteenAlign(static_cast<uint32_t>(baseM_));
if (baseM_ > MAX_BASEM) { baseM_ = MAX_BASEM; }         // 256
```

代入（BF16 占 2 字节，`mmDataTypeSize_ = 2`；`DOUBLE_BUFFER_L0A_L0B = 2`；`FP32_DATATYPE_SIZE = 4`）：

| 量 | 算式 | 结果 | 约束来源 |
|---|---|---|---|
| baseN | `BEST_BASEN` | **256** | 常量 |
| baseK | `(64 KB / 2) ÷ (256 × 2)` = 32768 ÷ 512 | **64** | L0B 开双缓冲后放 baseN × baseK 的 B 分片 |
| maxBaseM | `128 KB ÷ (256 × 4)` = 131072 ÷ 1024 | 128 | L0C 放 baseM × baseN 的 FP32 结果（L0C 不开双缓冲） |
| baseM | `min((64 KB / 2) ÷ (64 × 2), 128)` = min(256, 128) | **128** | L0A 开双缓冲 vs L0C 容量，取小 |

所以本文例子的基本块是 **baseM=128 × baseN=256 × baseK=64**。它的物理含义：Cube 一次从 L0A 取 128×64 的 A 分片、从 L0B 取 256×64 的 B 分片，在 L0C 里累加出一个 128×256 的 FP32 结果，沿 K 轴循环 K/baseK = 1024/64 = **16 次**。

**第三步：算 L1 的 stepKa / stepKb**（`CalcStepKaKb`）。L1 要同时放 A 和 B 的双缓冲，先扣掉 bias：

```cpp
// op_host/op_tiling/grouped_matmul_tiling.cpp（CalcStepKaKb）
uint64_t availableL1Size = compileInfoPtr->l1Size;                     // 512 KB
if (hasBias_) {
  availableL1Size -= static_cast<uint64_t>(baseN_) * static_cast<uint64_t>(4);  // bias 占 baseN × 4B
}
uint64_t l1ASize = baseM_ > baseN_ ? L1_PARTA_SIZE : availableL1Size - L1_PARTA_SIZE;  // L1_PARTA_SIZE = 256 KB
uint64_t l1BSize = availableL1Size - l1ASize;
mmStepKa = (l1ASize / 2UL) / (static_cast<uint64_t>(baseM_) * baseK_ * mmDataTypeSize_);
mmStepKb = (l1BSize / 2UL) / (static_cast<uint64_t>(baseN_) * baseK_ * mmDataTypeSize_);
// ... 把 stepKa 和 stepKb 对齐成倍数关系 ...
if (mmStepKa > mmStepKb) { mmStepKa = mmStepKa / mmStepKb * mmStepKb; }
else if (mmStepKa < mmStepKb) { mmStepKb = mmStepKb / mmStepKa * mmStepKa; }
```

代入：`availableL1 = 524288 − 256×4 = 523264`；`baseM(128) ≤ baseN(256)` → `l1B = 262144`，`l1A = 261120`。
`stepKa = 130560 ÷ (128×64×2) = 130560 ÷ 16384 = 7`；`stepKb = 131072 ÷ (256×64×2) = 4`；7 > 4 → `stepKa = 7/4×4 = 4`。于是 **stepKa = stepKb = 4**：L1 一次装 4 个 K 步的 A 和 B，`depthA1 = depthB1 = 4 × 2 = 8`（双缓冲）。K 轴 16 步被切成 16/4 = **4 次 L1 搬运**。

**第四步：每组切几块**。`singleM = baseM = 128`，`singleN = baseN = 256`（非量化下 `gmmBaseParams.singleN = 0`，kernel 退回 baseN）：

| 专家 i | $m_i$ | blockDimM = ⌈m_i / 128⌉ | blockDimN = ⌈4096 / 256⌉ | 基本块数 | M 尾块行数 |
|---|---|---|---|---|---|
| 0 | 96 | 1 | 16 | 16 | **96**（整块都是尾块） |
| 1 | 128 | 1 | 16 | 16 | 128（无尾块） |
| 2 | 160 | 2 | 16 | 32 | **32** |
| 3 | 128 | 1 | 16 | 16 | 128 |
| 4 | 96 | 1 | 16 | 16 | **96** |
| 5 | 160 | 2 | 16 | 32 | **32** |
| 6 | 128 | 1 | 16 | 16 | 128 |
| 7 | 128 | 1 | 16 | 16 | 128 |
| **合计** | 1024 | 10 | — | **160** | — |

把这张表"画"出来——每一行是一个专家，每个色块是一个 128 行 × 256 列的基本块，斜纹块是尾块（行数不足 128）：

<div style="display:flex;flex-direction:column;gap:3px;margin:8px 0;font-size:13px;">
  <div style="display:flex;align-items:center;gap:4px;"><span style="width:52px;color:#555;">专家 0</span><span style="background:repeating-linear-gradient(45deg,#c8e6c9,#c8e6c9 6px,#a5d6a7 6px,#a5d6a7 12px);padding:4px 8px;border-radius:3px;">96 行（尾块）× 16 块</span><span style="color:#2e7d32;">16 块</span></div>
  <div style="display:flex;align-items:center;gap:4px;"><span style="width:52px;color:#555;">专家 1</span><span style="background:#bbdefb;padding:4px 8px;border-radius:3px;">128 行 × 16 块</span><span style="color:#1565c0;">16 块</span></div>
  <div style="display:flex;align-items:center;gap:4px;"><span style="width:52px;color:#555;">专家 2</span><span style="background:#ffe0b2;padding:4px 8px;border-radius:3px;">128 行 × 16 块</span><span style="background:repeating-linear-gradient(45deg,#ffe0b2,#ffe0b2 6px,#ffcc80 6px,#ffcc80 12px);padding:4px 8px;border-radius:3px;">32 行（尾块）× 16 块</span><span style="color:#e65100;">32 块</span></div>
  <div style="display:flex;align-items:center;gap:4px;"><span style="width:52px;color:#555;">专家 3</span><span style="background:#bbdefb;padding:4px 8px;border-radius:3px;">128 行 × 16 块</span><span style="color:#1565c0;">16 块</span></div>
  <div style="display:flex;align-items:center;gap:4px;"><span style="width:52px;color:#555;">专家 4</span><span style="background:repeating-linear-gradient(45deg,#c8e6c9,#c8e6c9 6px,#a5d6a7 6px,#a5d6a7 12px);padding:4px 8px;border-radius:3px;">96 行（尾块）× 16 块</span><span style="color:#2e7d32;">16 块</span></div>
  <div style="display:flex;align-items:center;gap:4px;"><span style="width:52px;color:#555;">专家 5</span><span style="background:#ffe0b2;padding:4px 8px;border-radius:3px;">128 行 × 16 块</span><span style="background:repeating-linear-gradient(45deg,#ffe0b2,#ffe0b2 6px,#ffcc80 6px,#ffcc80 12px);padding:4px 8px;border-radius:3px;">32 行（尾块）× 16 块</span><span style="color:#e65100;">32 块</span></div>
  <div style="display:flex;align-items:center;gap:4px;"><span style="width:52px;color:#555;">专家 6</span><span style="background:#bbdefb;padding:4px 8px;border-radius:3px;">128 行 × 16 块</span><span style="color:#1565c0;">16 块</span></div>
  <div style="display:flex;align-items:center;gap:4px;"><span style="width:52px;color:#555;">专家 7</span><span style="background:#bbdefb;padding:4px 8px;border-radius:3px;">128 行 × 16 块</span><span style="color:#1565c0;">16 块</span></div>
  <div style="display:flex;align-items:center;gap:4px;border-top:1px solid #ccc;padding-top:4px;margin-top:2px;"><span style="width:52px;color:#333;"><b>合计</b></span><span style="color:#333;">8 个专家的 160 个块首尾相接，24 个核按 <code>curBlock += 24</code> 轮询</span><span style="background:#333;color:#fff;padding:2px 8px;border-radius:3px;"><b>160 块</b></span></div>
</div>

图中可以看到两件事：① 专家 0 / 4 的 96 行不够一个 baseM，整块都是尾块；② 专家 2 / 5 的 160 行比 128 多出 32 行，这 32 行单独占一个块——它们的 L0C 占用与 128 行整块相同，但有用计算只有 1/4。

160 个基本块分给 24 个 Cube 核：160 = 24 × 6 + 16，所以 **16 个核各做 7 块、8 个核各做 6 块**。注意"尾块"并不小多少——专家 2 的 160 行被切成 128 + 32，那个 32 行的块仍要占用一个完整的 128×256 L0C 空间，这是下一节负载均衡要解决的问题。

**第五步：收尾**（`RunFusionKernelTiling`）：

```cpp
// op_host/op_tiling/grouped_matmul_tiling.cpp（RunFusionKernelTiling）
tilingData.mmTilingData.set_usedCoreNum(usedCoreNum_);  // usedCoreNum is ai_core num
tilingData.gmmBaseParams.set_coreNum(usedCoreNum_);     // ai cube number
GMMSetTplTilingKey(context);
tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
context->SetBlockDim(usedCoreNum_);  // block dim is the number of aicube
```

`usedCoreNum_ = aicNum = 24`（非量化路径不调整核数），`SetBlockDim(24)`。

### 3.4 workspace 大小

```cpp
// op_host/op_tiling/grouped_matmul_tiling.cpp（DivideUbAndSetWorkspace）
size_t* workspaces = context->GetWorkspaceSizes(1);
workspaces[0] = SYS_WORKSPACE_SIZE;  // default size, 16 MB
if (weightDtype_ != ge::DT_INT8 && weightDtype_ != ge::DT_INT4) {
  return ge::GRAPH_SUCCESS;          // 非量化：只有系统 workspace，不申请用户 workspace
}
// ... 量化路径：反量化的 weight 搬运区 / per-token scale 等 ...
```

非量化路径的 workspace 就是 `SYS_WORKSPACE_SIZE = 16 MB` 的系统预留，**用户 workspace 为 0**——因为 A、B、C 都直接在 GM 和 L1/L0 之间搬运，不需要中间落盘。量化路径则不同：A8W8 会为 `FixedAxisMove`（定轴搬运）申请 `maxM × maxN × 4` 字节，per-token 量化会为 scale 广播申请额外空间（`SetWorkspscesPerTokenQuant`）。这些留给第 09 篇。

## 4. Device 侧：Kernel 设计

### 4.1 kernel 入口与按 key 分发

`op_kernel/grouped_matmul.cpp` 的入口是一个模板化的 `__global__` 函数，模板参数就是 §2.3 编码进 TilingKey 的那 11 个维度。非量化路径的分发树：

```cpp
// op_kernel/grouped_matmul.cpp（NO_QUANT 分支，节选）
#elif defined(GMM_FLOAT)
    // NO_QUANT
    if (GROUP_LIST_TYPE != GROUPED_MATMUL_GROUP_LIST_TYPE_SPARSEM &&
        IS_STATIC_TILING_API == 0 &&
        A8W4_KERNEL_TEMPLATE == GROUPED_MATMUL_A8W4_KERNEL_TEMPLATE_NONE) {
            if constexpr (TRANS_A == 0 && TRANS_B == 0 && AIV_AIC_RATIO == GROUPED_MATMUL_CUBE_ONLY) {
                    GMM_CUBE_IMP(GMMProcess, false, false, false, matmulCFGUnitFlag);
            } else if constexpr (TRANS_A == 0 && TRANS_B == 1 && AIV_AIC_RATIO == GROUPED_MATMUL_CUBE_ONLY) {
                    GMM_CUBE_IMP(GMMProcess, false, true, false, matmulCFGUnitFlag);
            } // ... TRANS_A == 1 走 MIX_AIC_1_1，AIV 侧 EmptyTensorCompute 清零 ...
    }
#endif
```

`GMM_CUBE_IMP` 宏把"构造 MatMul 对象 → 绑定 tiling → 构造计算类和调度类 → 执行"串起来：

```cpp
// op_kernel/grouped_matmul.cpp
#define GMM_CUBE_IMP(processClass, transA, transB, sync, cfg)                                     \
    do {                                                                                           \
        if ASCEND_IS_AIV {                                                                         \
            return;                                                                                \
        }                                                                                          \
        using matmulType = MMImplType<xType<transA>, weightType<transB>, yType, biasType, cfg>;    \
        matmulType::MT mm;                                                                         \
        GET_TILING_DATA_MEMBER(GMMTilingData, gmmBaseParams, gmmBaseParams_, tiling);              \
        GET_TILING_DATA_MEMBER(GMMTilingData, mmTilingData, mmTilingData_, tiling);                \
        GET_TILING_DATA_MEMBER_ADDR(GMMTilingData, gmmArray, gmmArrayAddr_, tiling);               \
        mm.SetSubBlockIdx(0);                                                                      \
        mm.Init(&mmTilingData_, &tPipe);                                                           \
        GMMCompute<matmulType, sync> computeOp(mm);                                                \
        computeOp.Init(x, weight, bias, /* scale, offset, antiquant..., */ groupList, perTokenScale, \
                       y, user1,  &gmmBaseParams_, &mmTilingData_, &tPipe);                        \
        processClass<decltype(computeOp)> op(computeOp);                                           \
        op.Init(&gmmBaseParams_, &mmTilingData_, gmmArrayAddr_, groupList, tiling);                \
        op.Process();                                                                              \
    } while (0)
```

三个细节：① `if ASCEND_IS_AIV { return; }`——纯 Cube 任务，向量核进来就退出；② `GET_TILING_DATA_MEMBER` 只拷贝 `gmmBaseParams` 和 `mmTilingData` 两个小结构体到栈上，`gmmArray`（3×128×4 = 1.5 KB）只取地址 `GET_TILING_DATA_MEMBER_ADDR`，避免占栈空间（设计文档 §3.1 特意说明了这一点）；③ `GMMCompute` 持有 `mm` 的引用，`GMMProcess` 持有 `GMMCompute` 的引用——**计算在下层，调度在上层**。

### 4.2 数据流

```mermaid
flowchart LR
    subgraph GM
        X["x GM: 1024 × 1024 × BF16, 2 MB"]
        W["weight GM: 8 × 1024 × 4096 × BF16, 64 MB"]
        B["bias GM: 8 × 4096 × BF16"]
        GL["groupList GM: 8 × INT64, cumsum"]
        Y["out GM: 1024 × 4096 × BF16, 8 MB"]
    end
    subgraph Core["一个 Cube 核处理一个基本块 (mIdx, nIdx)"]
        direction TB
        R["GMMProcess: 读 groupList 得 m_i, 算出本块的 xOffset / wOffset / outOffset"]
        R --> L1["L1 (512 KB): A 分片 128×64×2B × db, B 分片 256×64×2B × db, 每次 stepK=4 步"]
        L1 --> L0A["L0A 64 KB: 128 × 64 × 2B × db = 32 KB"]
        L1 --> L0B["L0B 64 KB: 256 × 64 × 2B × db = 64 KB"]
        L0A --> L0C["L0C 128 KB: 128 × 256 × FP32 = 128 KB, 沿 K 累加 16 次"]
        L0B --> L0C
        B --> L0C
        L0C --> Y
    end
    X --> L1
    W --> L1
    GL --> R
```

数据路径是标准 Cube MatMul：GM → L1（按 stepKa/stepKb 分批，双缓冲）→ L0A/L0B（按 baseM×baseK / baseN×baseK，双缓冲）→ L0C（FP32 累加 + bias）→ GM。GMM 特有的只有最上面那一层：**先用 groupList 把全局 blockIdx 翻译成"第几组、第几个 M 块、第几个 N 块"，再据此设置 x / weight / out 的 GM 偏移**。

### 4.3 核心计算步骤

**步骤 ①：从 groupList 读出每组的 M，并把所有组的基本块串成一条序列**（`GMMProcess::Process`）：

```cpp
// op_kernel/grouped_matmul.h
template <typename ComputeType>
__aicore__ inline void GMMProcess<ComputeType>::Process() {
    MNConfig mnConfig;
    if (gmmBaseParams->groupType != -1) {  // -1: no split
        if (unlikely(groupListPtr == nullptr)) { return; }
        preOffset = 0;
    }
    AscendC::WaitPreTaskEnd();
    for (uint32_t groupIdx = 0, count = 0; groupIdx < groupNum; ++groupIdx) {
        UpdateMnConfig(mnConfig);                                                  // 累加 xBaseOffset / yBaseOffset / wBaseOffset
        int32_t splitValue = GetSplitValueFromGroupList(groupIdx, preOffset, gmmBaseParams, groupListGm);
        SetMNConfig(splitValue, groupIdx, mnConfig);                               // m = splitValue, k/n 取 kList/nList
        if (mnConfig.m <= 0 || mnConfig.k <= 0 || mnConfig.n <= 0) { continue; }  // 该专家没有 token，跳过
        mnConfig.blockDimM = Ceil(mnConfig.m, mnConfig.singleM);                   // ⌈m_i / 128⌉
        mnConfig.blockDimN = Ceil(mnConfig.n, mnConfig.singleN);                   // ⌈4096 / 256⌉ = 16

        uint32_t curCount = count + mnConfig.blockDimM * mnConfig.blockDimN;       // 到本组为止的总块数
        uint32_t curBlock = coreIdx >= count ? coreIdx : coreIdx + gmmBaseParams->coreNum;
        uint32_t thresholdM_dimN = thresholdBlockNum * mnConfig.blockDimN;

        while (curBlock < curCount) {
            MNBlockIdxCompute(mnConfig, curBlock, count, thresholdM_dimN);         // 全局块号 → (mIdx, nIdx)
            computeOp.MMCompute(groupIdx, mnConfig, coreIdx);                      // 算一块
            computeOp.VectorCompute(mnConfig);                                     // 非量化：空函数
            curBlock += gmmBaseParams->coreNum;                                    // 轮询：下次隔 coreNum 个块再来
        }
        count = curCount % gmmBaseParams->coreNum;                                 // ★ 跨组续接轮询
    }
    computeOp.PostCompute();
    AscendC::SetNextTaskStart();
}
```

这段 30 行的循环是 GMM 的调度核心。用 §1.3 的例子逐组跟踪（coreNum = 24，块号从 0 起全局编号）：

| 组 | $m_i$ | 块数 | `count`（进入时） | `curCount` | 哪些核做哪些块 | `count`（离开时） |
|---|---|---|---|---|---|---|
| 0 | 96 | 16 | 0 | 16 | 核 0–15 各做 1 块（块 0–15）；核 16–23 不做 | 16 % 24 = **16** |
| 1 | 128 | 16 | 16 | 32 | `curBlock = coreIdx ≥ 16 ? coreIdx : coreIdx + 24`：核 16–23 做块 16–23，核 0–7 做块 24–31；核 8–15 不做 | 32 % 24 = **8** |
| 2 | 160 | 32 | 8 | 40 | `curBlock = coreIdx ≥ 8 ? coreIdx : coreIdx + 24`：核 8–23 做块 8–23，核 0–7 做块 24–31；再加 24 后核 8–15 做块 32–39 | 40 % 24 = **16** |
| 3 | 128 | 16 | 16 | 32 | 同组 1 的模式：核 16–23 和核 0–7 各 1 块 | 8 |
| … | … | … | … | … | … | … |

`count` 的作用是让轮询**跨组不归零**：组 0 结束时块号停在 16，组 1 就从核 16 接着发，而不是又从核 0 开始——否则每组都让同一批核先干活，小专家组会反复让后半截核空转。跟踪到 8 组结束，160 个块恰好按 7/6 分配到 24 个核（§3.3 第四步）。

`GetSplitValueFromGroupList` 则解释了 cumsum 与 count 的差别：

```cpp
// op_kernel/grouped_matmul_utils.h
__aicore__ inline int32_t GetSplitValueFromGroupList(uint32_t groupIdx, int32_t &preOffset,
                                                     const GMMBaseParams* __restrict &gmmBaseParams,
                                                     const GlobalTensor<int64_t> &groupListGm) {
    int32_t splitValue = 0;
    if (likely(gmmBaseParams->groupType != -1)) {  // -1: no  need to split
        if (gmmBaseParams->groupListType == 0) {
            int32_t offset = static_cast<int32_t>(groupListGm.GetValue(groupIdx));
            splitValue = offset - preOffset;       // cumsum：本组 M = 本组 cumsum − 上一组 cumsum
            preOffset = offset;
        } else {
            splitValue = static_cast<int32_t>(groupListGm.GetValue(groupIdx));  // count：直接就是 M
        }
    }
    return splitValue;
}
```

用例子验证：`groupList = [96, 224, 384, …]`，组 0：`96 − 0 = 96`；组 1：`224 − 96 = 128`；组 2：`384 − 224 = 160`。`groupListGm.GetValue` 是一条标量 GM 读指令，每组一次，8 组共 8 次，开销可忽略。

把"分组 → 展平 → 轮询"这三步画在一起：

```mermaid
flowchart LR
    subgraph X["x [1024, K] 按专家分组, 每组 M 不同"]
        direction TB
        G0["专家 0: 96 行, blockDimM 1 乘 16 = 16 块"]
        G1["专家 1: 128 行, 1 乘 16 = 16 块"]
        G2["专家 2: 160 行, 2 乘 16 = 32 块"]
        GR["专家 3 到 7: 共 96 块"]
    end
    subgraph Q["展平成一条全局基本块队列, 共 160 块"]
        direction LR
        Q0["0 到 15"]
        Q1["16 到 31"]
        Q2["32 到 63"]
        Q3["64 到 159"]
    end
    subgraph CORES["24 个 Cube 核按步长 24 轮询取块"]
        direction TB
        C0["核 0: 组 0 取 1 块, 组 1 取 1 块, 组 2 取 1 块, 以此类推"]
        C8["核 8: 组 0 与组 1 不取, 组 2 取 2 块"]
        C16["核 16: 组 0 不取, 组 1 取 1 块"]
    end
    X -->|"每块 128 行乘 256 列, 由 baseM 与 baseN 决定"| Q
    Q -->|"curBlock 加 coreNum, count 取 curCount 模 coreNum"| CORES
```

这张图的关键是中间那一层：**分组信息在进入调度之前就被"压平"了**。一旦块号进入全局队列，核不再关心它属于哪个专家——`MNBlockIdxCompute` 只用 `curBlock - count` 算出组内的 (mIdx, nIdx)，再由 `MMCompute` 用 `groupIdx` 去取对应专家的 weight 和 x 偏移。专家的边界只体现在 `count` 的相位变化上。

**步骤 ②：把全局块号翻译成 (mIdx, nIdx)**（`MNBlockIdxCompute`）：

```cpp
// op_kernel/grouped_matmul.h
__aicore__ inline void MNBlockIdxCompute(MNConfig &mnConfig, const uint32_t curBlock,
    const uint32_t count, const uint32_t thresholdM_dimN) {
    if (mnConfig.blockDimM <= thresholdDimM || thresholdDimM == 1) {
        mnConfig.mIdx = (curBlock - count) / mnConfig.blockDimN;     // 行优先：先沿 N 扫完一行再换 M
        mnConfig.nIdx = (curBlock - count) % mnConfig.blockDimN;
    } else {
        // ... blockDimM > 5（thresholdDimM）时走"对角线"映射，见 §5.2 ...
    }
}
```

本文例子所有组的 `blockDimM ≤ 2 ≤ thresholdDimM(5)`，走的是简单的行优先映射：块号 `(curBlock − count)` 除以 16 得 M 块号、取余得 N 块号。

**步骤 ③：算一个基本块**（`GMMCompute::MMCompute`）：

```cpp
// op_kernel/grouped_matmul.h
template <typename mmType, bool sync>
__aicore__ inline void GMMCompute<mmType, sync>::MMCompute(uint32_t groupIdx, MNConfig& mnConfig, uint32_t coreIdx) {
    if (subBlockIdx != 0) { return; }
    uint32_t tailN = mnConfig.nIdx * mnConfig.singleN;                                   // 本块在 N 轴的起点
    uint32_t curSingleN = mnConfig.nIdx < mnConfig.blockDimN - 1 ? mnConfig.singleN : mnConfig.n - tailN;
    uint32_t curSingleM = mnConfig.mIdx < mnConfig.blockDimM - 1 ? mnConfig.singleM
                                                                 : mnConfig.m - mnConfig.mIdx * mnConfig.singleM;  // ★ 尾块：真实行数
    uint64_t xOffset = mnConfig.mIdx * mnConfig.singleM * mnConfig.k;                    // 块内第 mIdx 行块在 x 中的起点
    uint64_t outOffset = mnConfig.mIdx * mnConfig.singleM * mnConfig.n + tailN;
    // init global buffer
    if (singleX == 0) {
        xGm.SetGlobalBuffer(GetTensorAddr<AT>(groupIdx, xTensorPtr));
    } else {
        xGm.SetGlobalBuffer(GetTensorAddr<AT>(0, xTensorPtr) + mnConfig.xBaseOffset);   // ★ 加上前面所有组的偏移
    }
    GlobalTensor<BT> weightGmLocal = SetGlobalBufferW(groupIdx, tailN, mnConfig);        // 第 groupIdx 个专家的权重 + tailN
    mm.SetOrgShape(mnConfig.m, mnConfig.n, mnConfig.k);                                  // 原始 shape（本组的 m/n/k）
    mm.SetSingleShape(curSingleM, curSingleN, mnConfig.k);                               // 本块真实 shape（尾块会小于 baseM）
    mm.SetTensorA(xGm[xOffset], transposeX);
    mm.SetTensorB(weightGmLocal, transposeW);
    SetGlobalBufferBias(groupIdx, tailN, mnConfig);
    if (singleY == 0) {
        yGm.SetGlobalBuffer(GetTensorAddr<CT>(groupIdx, yTensorPtr));
    } else {
        yGm.SetGlobalBuffer(GetTensorAddr<CT>(0, yTensorPtr) + mnConfig.yBaseOffset);
    }
    mm.template IterateAll<sync>(yGm[outOffset], 0);                                     // 一次调用完成整块的 K 循环 + 搬出
}
```

尾块的处理就藏在 `curSingleM` 这一行：块号等于 `blockDimM − 1` 时，真实行数是 `m − mIdx × singleM`，比如专家 2 的第二块 `curSingleM = 160 − 128 = 32`。`SetSingleShape(32, 256, 1024)` 让 MatMul 高阶 API 只搬 32 行 A、只写 32 行 C，**L0C 里 128×256 的空间只用 32 行**。`SetOrgShape` 和 `SetSingleShape` 分开设置是高阶 API 的要求：前者用于 tiling 校验，后者才是真正的搬运 shape。

### 4.4 用 §1.3 的 shape 走一遍单个核的执行

以**核 8** 为例，按 §4.3 的跟踪表，它在组 0 和组 1 各分到 0 块，在组 2 分到 2 块（块 8 和块 32）。看块 8（组 2，`mIdx = 8/16 = 0`，`nIdx = 8%16 = 8`）：

| 项 | 算式 | 结果 |
|---|---|---|
| 组 2 的起点 `xBaseOffset` | (96 + 128) × 1024 | 229,376 个元素 |
| 本块 `xOffset` | 0 × 128 × 1024 + 229,376 | 229,376 |
| 本块 x 搬运量 | 128 行 × 1024 × 2 B | **256 KB** |
| 本块 weight 起点 | 专家 2 × (1024 × 4096) + 8 × 256 列 | 8,388,608 + 2048 |
| 本块 weight 搬运量 | 256 列 × 1024 × 2 B | **512 KB** |
| 本块 out 起点 | (224) × 4096 + 8 × 256 | 919,552 |
| 本块写出量 | 128 × 256 × 2 B | **64 KB** |
| K 轴循环 | 1024 / baseK 64 | 16 次 L0 累加 |
| L1 搬运次数 | 16 / stepK 4 | 4 次，每次 A 128×256×2B = 64 KB、B 256×256×2B = 128 KB |

块 32 是组 2 的第二行块（`mIdx = 1`，`nIdx = 0`），`curSingleM = 32`：x 只搬 32 × 1024 × 2 = 64 KB，weight 仍要搬满 512 KB（B 不随 M 变），out 写 32 × 256 × 2 = 16 KB。可以看到**尾块的 Cube 时间几乎和整块一样长（K 循环次数相同），只是访存少了一些**——这就是为什么块数而不是行数才是负载的度量单位。

核 8 全程：2 块 × (256+512+64 KB) ≈ 1.6 MB 搬运；而分到 7 块的核（如核 9–15）是 7 × 832 KB ≈ 5.7 MB。24 个核的平均是 160/24 ≈ 6.67 块，最忙与最闲相差 1 块（约 15%），这就是轮询调度能达到的均衡度。

### 4.5 内存管理与容量验证

| 存储层级 | 占用项 | 算式 | 大小 | 容量 | 是否满足 |
|---|---|---|---|---|---|
| L0A | A 分片 × 双缓冲 | 128 × 64 × 2 B × 2 | 32 KB | 64 KB | ✓（剩 32 KB） |
| L0B | B 分片 × 双缓冲 | 256 × 64 × 2 B × 2 | 64 KB | 64 KB | ✓（刚好满，这就是 baseK 的约束来源） |
| L0C | 结果 FP32，不开双缓冲（`set_dbL0C(1)`） | 128 × 256 × 4 B | 128 KB | 128 KB | ✓（刚好满，这就是 baseM 的约束来源） |
| L1 | A：depthA1=8 × 128 × 64 × 2 B | 131,072 B | 128 KB | 512 KB | ✓ |
| L1 | B：depthB1=8 × 256 × 64 × 2 B | 262,144 B | 256 KB | | ✓ |
| L1 | bias | 256 × 4 B | 1 KB | | ✓ |
| L1 | **合计** | | **385 KB** | 512 KB | ✓（剩 127 KB） |
| UB | 非量化不用 | 0 | 0 | 192 KB | — |

这张表解释了 §3.3 的三个数为什么是 128 / 256 / 64：`baseK=64` 让 L0B 双缓冲正好填满，`baseM=128` 让 L0C 正好填满，而 `stepK=4` 让 L1 剩余约 25% 空间——这些"刚好填满"不是巧合，而是 `CalMMTiling` 用除法反推的结果。

## 5. 性能设计

### 5.1 负载均衡：跨组轮询与"块"而非"行"

§4.3 已经展开了核心机制，这里总结设计意图。GMM 面对的是**变长、动态**的负载：每组的 M 在 Host 侧未知，有的专家甚至一个 token 都没有（`m ≤ 0` 直接 `continue`）。如果按"每组固定分几个核"的静态策略，M=96 的组和 M=160 的组会得到同样的核数，小组成员提前空闲。GMM 的做法是把**所有组的所有基本块展平成一条全局队列**，每个核按 `coreNum` 为步长轮询取块。这样：

1. 负载单位是"块"（baseM × baseN），每块耗时近似相等，块数均衡 ≈ 时间均衡；
2. `count = curCount % coreNum` 保证跨组时轮询相位连续，避免每组开头都从核 0 起跳；
3. 不需要 Host 侧预知每组的 M，天然支持 `groupList` 是 Device 张量。

代价是尾块：M=160 被切成 128 + 32，32 行的尾块和 128 行的整块耗时接近，相当于多花了一个块的时间。当 baseM 相对于 M 偏大时，这个浪费会更明显——这也是 `tuningConfigOptional` 的第一个元素（"各专家处理 token 数的预期值"）能让 tiling 选更合适 baseM 的原因。

### 5.2 对角线分核：错开 L2 访问

`MNBlockIdxCompute` 的 `else` 分支处理 `blockDimM > thresholdDimM(5)` 的大 M 场景。设计文档（`docs/GroupedMatmul算子设计介绍.md` §3.4）解释了动机：行优先分块时，同一时刻 24 个核可能在读**同一个 A 分片**（同 M 块、不同 N 块），或者读 weight 的相邻列——L2 cache 的局部性反而变差。对角线策略让块号到 (mIdx, nIdx) 的映射沿"对角线"走：相邻核的 M 块号和 N 块号同时递增，使同一时刻各核访问的 A、B 区域彼此错开。`thresholdBlockNum = 8` 和 `thresholdDimM = 5` 都是注释里写明的"obtained by tests"的经验值。本文例子的 `blockDimM ≤ 2`，不会触发这条路径；只有单个专家的 M 超过 5 × 128 = 640 行时才会用到。

### 5.3 L2 cache 提示与双缓冲

```cpp
// op_kernel/grouped_matmul.h（SetGlobalBufferW）
#if !(defined(ASCENDC_OOM) && ASCENDC_OOM == 1)
    if (mnConfig.blockDimM == 1) {
        weightGmLocal.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
#endif
```

当某组只有一个 M 块（`blockDimM == 1`，本文例子中 6 个组都是），weight 的每一列只会被读**一次**，不会被复用——这时告诉硬件"别占 L2"，把 L2 留给 x 和 out。反过来，`blockDimM ≥ 2` 时同一列 weight 会被多个 M 块复用，默认的 cache 策略就能命中。这是一条非常"便宜"的优化：一次 `SetL2CacheHint` 调用，没有额外计算。

双缓冲（double buffer）在 L0A、L0B 和 L1 三层同时开启（`depthA1 = stepKa × 2`，`DOUBLE_BUFFER_L0A_L0B = 2`），让"搬下一片"和"算当前片"重叠；L0C 则显式关闭双缓冲（`set_dbL0C(1)`），因为 128 KB 的 L0C 只够放一个 baseM × baseN 的 FP32 结果。`mm.IterateAll` 内部按这些参数自动生成流水，GMM 的 kernel 代码里看不到手写的 `CopyIn / Compute / CopyOut` 三阶段——这是使用 MatMul 高阶 API 的直接收益。另一个收益是**纯 Cube 带来的核级并行**：非量化路径把 AIV 全部空出来（`if ASCEND_IS_AIV { return; }`），24 个 AIC 各占一个 AI Core、48 个 AIV 闲置，框架可以把其他算子的 Vector 任务调度到这些空核上；量化路径则相反，Vector 核要承担反量化和 scale 乘法，所以 `AIV_AIC_RATIO` 至少是 1:1。

## 6. 调用与测试

### 6.1 aclnn 两段式接口

```cpp
// gmm/grouped_matmul/docs/aclnnGroupedMatmulV5.md
aclnnStatus aclnnGroupedMatmulV5GetWorkspaceSize(
    const aclTensorList *x, const aclTensorList *weight, const aclTensorList *biasOptional,
    const aclTensorList *scaleOptional, const aclTensorList *offsetOptional,
    const aclTensorList *antiquantScaleOptional, const aclTensorList *antiquantOffsetOptional,
    const aclTensorList *perTokenScaleOptional, const aclTensor     *groupListOptional,
    const aclTensorList *activationInputOptional, const aclTensorList *activationQuantScaleOptional,
    const aclTensorList *activationQuantOffsetOptional,
    int64_t splitItem, int64_t groupType, int64_t groupListType, int64_t actType,
    aclIntArray *tuningConfigOptional,
    aclTensorList *out, aclTensorList *activationFeatureOutOptional, aclTensorList *dynQuantScaleOutOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor);
aclnnStatus aclnnGroupedMatmulV5(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

21 个参数里，非量化场景只需要填 `x / weight / biasOptional / groupListOptional / splitItem / groupType / groupListType / out`，其余全部 `nullptr`。`examples/test_aclnn_grouped_matmul.cpp` 的核心部分：

```cpp
// gmm/grouped_matmul/examples/test_aclnn_grouped_matmul.cpp（节选）
std::vector<std::vector<int64_t>> xShape = {{512, 256}};
std::vector<std::vector<int64_t>> weightShape = {{2, 256, 256}};   // [g, K, N]
std::vector<std::vector<int64_t>> biasShape = {{2, 256}};
std::vector<std::vector<int64_t>> yShape = {{512, 256}};
std::vector<int64_t> groupListShape = {{2}};
std::vector<int64_t> groupListData = {256, 512};                   // cumsum：两组各 256 行
// ...
int64_t splitItem = 3;      // y 是单 tensor
int64_t groupType = 0;      // M 轴分组
int64_t groupListType = 0;  // cumsum
int64_t actType = 0;
std::vector<int64_t> tuningConfigData = {512};
// ... CreateAclTensorList / CreateAclTensor_New<int64_t>(groupListData, ...) ...
ret = aclnnGroupedMatmulV5GetWorkspaceSize(x, weight, bias, scale, offset, antiquantScale, antiquantOffset,
        perTokenScale, groupedList, activationInput, activationQuantScale, activationQuantOffset,
        splitItem, groupType, groupListType, actType, tuningConfig, out, activationFeatureOut,
        dynQuantScaleOut, &workspaceSize, &executor);
ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
ret = aclnnGroupedMatmulV5(workspaceAddr, workspaceSize, executor, stream);
ret = aclrtSynchronizeStream(stream);
```

值得注意的是 `groupList` 用 `CreateAclTensor_New<int64_t>` 单独创建——它是一个 `aclTensor`（不是 `aclTensorList`），dtype 必须是 `ACL_INT64`。要复现本文的例子，把 shape 改成 `x={{1024,1024}}`、`weight={{8,1024,4096}}`、`groupListData={96,224,384,512,608,768,896,1024}` 即可。

### 6.2 UT 的组织方式

| 目录 | 文件 | 测什么 |
|---|---|---|
| `tests/ut/op_host/` | `test_grouped_matmu_tiling.cpp` | 用 mock 的平台参数（24 AIC / 48 AIV / L0A=L0B=64 KB / L0C=128 KB / L1=512 KB / UB=192 KB）构造 `TilingContext`，对各种 dtype / 转置 / groupType 组合断言 tiling key、block dim、baseM/baseN/baseK、workspace |
| `tests/ut/op_host/` | `test_grouped_matmul_infershape.cpp` | 各种单/多 tensor 组合下的输出 shape / dtype 推导与非法输入报错 |
| `tests/ut/op_host/op_api/` | `test_aclnn_grouped_matmul.cpp` | aclnn 接口层参数校验 |
| `tests/ut/op_kernel/` | `test_grouped_matmul.cpp` + `grouped_matmul_tiling_def.h` | 用预生成的 tiling 二进制驱动 kernel，与 NumPy / PyTorch 按 `y = x @ w + b` 逐组算出的 golden 比对 |

Host 侧 UT 的价值在于把 §3.3 的算式固化成了断言：如果有人改了 `BEST_BASEN` 或 L0 的分配策略，`baseM/baseN/baseK` 的期望值会立刻失败。Device 侧 UT 则覆盖了尾块、空组（`m=0`）、cumsum/count 两种 groupList 形式。

## 7. 面试与工作中怎么讲这个算子

**Q1：GroupedMatMul 和 BatchMatMul 的区别是什么？为什么不能直接用 BatchMatMul？**

A：BatchMatMul 要求每组的 M 相同（shape `[b, m, k]`），而 MoE 里每个专家分到的 token 数由路由动态决定，各不相同。GMM 用一个 `[M_total, K]` 的 x 加一个 Device 侧 `groupList` 来描述"哪几行属于哪个专家"，Host 侧 tiling 时不需要知道每组的 M，分组在 kernel 里完成。

**Q2：Host 侧 tiling 不知道每组的 M，那 baseM 怎么定？多核怎么分？**

A：baseM/baseN/baseK 只依赖硬件容量和最大的那个维度：baseN 是常量 256，baseK 由 L0B 双缓冲反推（本文 64），baseM 由 L0A 双缓冲和 L0C 容量取小（本文 128）。多核分配不在 Host 做，而是 kernel 里把所有组的基本块展平成全局队列，每个核按 `coreNum` 步长轮询，`count = curCount % coreNum` 保证跨组相位连续。这样负载单位是"块"，与每组的 M 无关。

**Q3：有的组 96 行、有的组 160 行，负载不均怎么办？**

A：两层。第一层是上面的轮询调度，块数均衡就等于时间均衡，本文 160 块 / 24 核 = 6 或 7 块，差距不超过 1 块。第二层是尾块处理：160 行切成 128 + 32，`SetSingleShape(32, 256, K)` 让尾块少搬 A、少写 C。尾块的 Cube 时间和整块接近（K 循环一样多），所以尾块数是额外的开销；`tuningConfigOptional` 可以告诉 tiling 预期的每专家 token 数，让它选更贴合的 baseM。

**Q4：为什么 weight 有时设置 `CACHE_MODE_DISABLE`？**

A：当某组只有一个 M 块时，weight 的每一列只会被读一次，不会被复用，占着 L2 没有收益；关掉它的 L2 缓存，把 L2 让给会被反复访问的 x 和 out。这是 `GMMCompute::SetGlobalBufferW` 里的一个分支，`blockDimM ≥ 2` 时则保持默认缓存。

**Q5：非量化 GMM 为什么是纯 Cube？量化版本变了什么？**

A：BF16 × BF16 + bias 在 Cube 里一步完成（bias 在 L0C 累加时加上），Vector 没有活干，所以 kernel 入口让 AIV 直接返回，`AIV_AIC_RATIO = CUBE_ONLY`。量化版本里 Cube 算出的是 INT32，需要 Vector 做反量化、乘 scale、cast，所以 AIV:AIC 至少 1:1，UB 要分配输入/输出/临时缓冲，workspace 可能要放中间结果。

**Q6：`groupList` 的 cumsum 和 count 两种形式，kernel 里怎么处理？**

A：`GetSplitValueFromGroupList` 一个函数：`groupListType == 0` 时用本组值减上一个累积值并更新 `preOffset`，否则直接取值。Host 侧只做合法性检查（cumsum 要求非递减，count 要求非负，总和不超过 x 的行数）。

## 8. 参考资料

- 仓库与文档：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md)
- GMM 算子：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/README.md) · [aclnn V5 接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/docs/aclnnGroupedMatmulV5.md) · [设计介绍](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/docs/GroupedMatmul算子设计介绍.md)
- Host 侧源码：[grouped_matmul_tiling.h](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.h) · [grouped_matmul_tiling.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.cpp) · [grouped_matmul_host_util.h](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/op_host/grouped_matmul_host_util.h)
- Device 侧源码：[grouped_matmul.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/op_kernel/grouped_matmul.cpp) · [grouped_matmul.h](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/op_kernel/grouped_matmul.h) · [grouped_matmul_utils.h](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/op_kernel/grouped_matmul_utils.h) · [grouped_matmul_tiling_key.h](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/op_kernel/grouped_matmul_tiling_key.h)
- 示例与测试：[test_aclnn_grouped_matmul.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/examples/test_aclnn_grouped_matmul.cpp) · [test_grouped_matmu_tiling.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul/tests/ut/op_host/test_grouped_matmu_tiling.cpp)
- 前后篇：第 04 篇 MoE 路由（`moe_init_routing` 等，产出本文的 `x` 与 `groupList`）· 第 09 篇 GMM 量化版本（A16W8 / A8W8 / A8W4 路径）
- Ascend C 文档：[《Ascend C 算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)（重点看 MatMul 高阶 API 与 Tiling 章节）

<!-- 事实核对记录
1. BEST_BASEN = 256、MAX_BASEM = 256、L1_PARTA_SIZE = 256*1024、DOUBLE_BUFFER_L0A_L0B = 2、FP32_DATATYPE_SIZE = 4、SYS_WORKSPACE_SIZE = 16MB
   → gmm/grouped_matmul/op_host/grouped_matmul_host_util.h:34,38,46,79,103,105
2. CalMMTiling 中 baseK = (l0BSize/2)/(baseN*mmDataTypeSize)，maxBaseM = l0CSize/(baseN*4)，baseM = min((l0ASize/2)/(baseK*size), maxBaseM)
   → gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.cpp:1491-1517
3. SplitMSingleXSingleWeightSingleY: groupNum_ = wShape.GetDim(0)，mList_[0] = -1，kList_[0]/nList_[0] 填入
   → gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.cpp:286-300
4. GMMProcess::Process 的轮询调度：blockDimM = Ceil(m, singleM)，curBlock += coreNum，count = curCount % coreNum
   → gmm/grouped_matmul/op_kernel/grouped_matmul.h:260-281
5. GetSplitValueFromGroupList：groupListType==0 时 splitValue = offset - preOffset，否则直接 GetValue
   → gmm/grouped_matmul/op_kernel/grouped_matmul_utils.h:300-314
6. GMMCompute::MMCompute：curSingleM 尾块 = m - mIdx*singleM；SetOrgShape(m,n,k) + SetSingleShape(curSingleM, curSingleN, k)；IterateAll(yGm[outOffset], 0)
   → gmm/grouped_matmul/op_kernel/grouped_matmul.h:518-562
7. GMM_CUBE_IMP 宏：if ASCEND_IS_AIV return；mm.Init(&mmTilingData_, &tPipe)；GMMCompute → GMMProcess → Process
   → gmm/grouped_matmul/op_kernel/grouped_matmul.cpp:170-188
8. 非量化分发：TRANS_A==0 && TRANS_B==0 && AIV_AIC_RATIO==GROUPED_MATMUL_CUBE_ONLY → GMM_CUBE_IMP(GMMProcess,...)
   → gmm/grouped_matmul/op_kernel/grouped_matmul.cpp:521-527
9. GROUPED_MATMUL_CUBE_ONLY = 0、GROUPED_MATMUL_AIV_AIC_RATIO_1 = 1、GMM_TPL_BF16 = 27；非量化模板 SET_GMM_NO_QUANT_TPL_ARGS(MIX_AIC_1_0, ..., CUBE_ONLY)
   → gmm/grouped_matmul/op_kernel/grouped_matmul_tiling_key.h:27,46,47,342-347
10. GMMSetTplTilingKey 调用 GET_TPL_TILING_KEY(x dtype, w dtype, y dtype, transX, transW, groupListType, isStaticTilingApi, a8w4, a16w8, aivAicRatio, isFixedAxis)
    → gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.cpp:1047-1100
11. CalcStepKaKb：availableL1Size 扣 bias baseN*4；l1ASize/l1BSize 按 baseM>baseN 分配；stepKa/stepKb 对齐为倍数
    → gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.cpp:1325-1373
12. GMMSetMMTiling：depthA1 = stepKa*DOUBLE_BUFFER_STEPKA_STEPKB*stepM，set_dbL0C(1)，stepM=stepN=1
    → gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.cpp:1400-1424
13. DivideUbAndSetWorkspace：workspaces[0] = SYS_WORKSPACE_SIZE；非 INT8/INT4 weight 直接 return
    → gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.cpp:665-671
14. UT mock 平台参数：aicNum=24, aivNum=48, ubSize=196608, l1Size=524288, l0CSize=131072, l0ASize=65536, l0BSize=65536
    → gmm/grouped_matmul/tests/ut/op_host/test_grouped_matmu_tiling.cpp:48-55
15. SetGlobalBufferW：mnConfig.blockDimM == 1 时 SetL2CacheHint(CACHE_MODE_DISABLE)
    → gmm/grouped_matmul/op_kernel/grouped_matmul.h:508-512
16. thresholdBlockNum = 8、thresholdDimM = 5（非 200 系列）；MNBlockIdxCompute 的行优先映射 mIdx = idx / blockDimN
    → gmm/grouped_matmul/op_kernel/grouped_matmul.h:23-31,90-94
17. 接口文档 groupListType 语义（0 cumsum 非递减 / 1 count / 2 [E,2]）及 M=789/E=9 示例
    → gmm/grouped_matmul/docs/aclnnGroupedMatmulV5.md:528,738-755
18. aclnnGroupedMatmulV5GetWorkspaceSize 原型 21 参数；example shape x={512,256}, weight={2,256,256}, groupList={256,512}, splitItem=3, groupType=0, groupListType=0
    → gmm/grouped_matmul/docs/aclnnGroupedMatmulV5.md:41-63；gmm/grouped_matmul/examples/test_aclnn_grouped_matmul.cpp:126-155
19. TilingData 结构：GMMBaseParams 字段名（groupNum/coreNum/singleWeight/singleX/singleY/groupType/singleN/groupListType/m/hasBias/workspaceSize）、GMMArray 三个 128 长数组、GMMTilingData = Base + Array + TCubeTiling
    → gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.h:26-97

待确认项：
- 第 04 篇、第 09 篇的文件名与具体内容尚未定稿，本文只按主题（MoE 路由 / GMM 量化）衔接，未加文件链接。
- A3 真机的 L0A/L0B/L0C/L1 容量本文取自 UT mock 值（24 AIC、64/64/128/512 KB），真机值由 PlatformAscendC 运行时读取，未在真机上验证。
- 设计文档提到的"量化场景 UB 28 份 × 6 KB = 168 KB"只用于第 09 篇的衔接描述，本文未展开核对量化 kernel 的 UB 分配代码。
-->
