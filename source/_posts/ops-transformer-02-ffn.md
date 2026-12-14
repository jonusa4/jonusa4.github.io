---
title: ops-transformer 算子精读（02）：FFN——从 Vector 走向 Cube 的第一个 MatMul 算子
date: 2026-12-14 11:00:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, FFN, MatMul, Cube]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）阅读源码整理。所有代码片段均直接摘自仓库，文中路径相对于仓库根目录；文中数字均按源码算法用 §1.3 的 shape 手算，算式随文给出。

## 0. 为什么讲这个算子（岗位视角）

第 01 篇的 RoPE 是一个"纯 Vector"算子：数据 GM → UB → 向量指令 → GM，tiling 只需回答"每个核处理哪几行"。从本篇开始，我们进入 NPU 上真正吃算力的部分——**矩阵乘（MatMul）**。FFN（Feed-Forward Network，前馈网络）是 Transformer 里除注意力之外最大的计算块，占大模型参数量的大头；它在昇腾上的实现把 **Cube（矩阵乘单元）与 Vector（向量单元）的协同**、**L1/L0 分级内存的切分**、**GM workspace 中转**、**核间同步** 这几件事全部串在一个算子里，是理解 `matmul_all_reduce`、`grouped_matmul`、`flash_attention_score` 之前必须迈过的门槛。

| 岗位 JD 关键词 | 本算子对应的技术点 | 本文对应章节 |
|---|---|---|
| 熟悉 Ascend C / CANN 算子开发 | `OpDef` 注册、`IMPL_OP_OPTILING`、`GET_TILING_DATA` / `TILING_KEY_IS` 分发 | §2、§3.1、§4.1 |
| 理解 AI Core 架构（Cube/Vector、L0A/L0B/L0C/L1/UB） | `baseM/baseN/baseK` 如何由 L0 容量反推、L1 的 `depthA1/depthB1`、UB 的分份 | §3.3、§4.5 |
| MatMul tiling 与多核切分 | `MatmulApiTiling` + 设备侧 `KernelTiling()` 把 M×N 切到 20 个核 | §3.3、§4.2 |
| Cube-Vector 融合算子 | Cube 结果写 workspace → Vector 做激活 → 回 Cube 做第二个 MatMul | §4.3、§4.4 |
| MoE / 大模型推理场景 | `expert_tokens` 区分 FFN 与 MoeFFN，专家并行分核 | §1.2、§5 |
| 性能优化（双缓冲、流水、同步） | L0A/L0B 双缓冲、MM2 与下一轮 MM1 重叠、`SyncAll` 时机 | §5 |

## 1. 算子是什么

### 1.1 基本信息

| 项目 | 内容（来源：`ffn/ffn/README.md`、`op_host/ffn_def.cpp`） |
|---|---|
| 算子名 | `FFN`，目录 `ffn/ffn/`；提供 FFN 与 MoeFFN 两种计算 |
| 芯片支持 | README 产品表：Atlas A3 训练/推理系列 √，Kirin X90 / 9030 √；Ascend 950PR/950DT、A2 训练/推理系列、Atlas 200I/500 A2 等标 ×（但 `ffn_def.cpp:163-164` 对 `ascend910b`/`ascend910_93` 都注册了配置，UT 也跑在 `Ascend910B3` 上——见文末"待确认"） |
| 输入 `x` | 必选，FP16 / BF16 / INT8，ND，2～8 维 `[..., K1]`，高维会被折叠成 M 轴 |
| 输入 `weight1` / `weight2` | 必选，FP16 / BF16 / INT8 / INT4；无专家时 `[K1, N1]` / `[K2, N2]`，有专家时 `[E, K1, N1]` / `[E, K2, N2]` |
| 输入 `expert_tokens` | 可选，INT64，**Device 侧 aclTensor**，长度 ≤ 256；不传 → FFN，传 → MoeFFN |
| 输入 `bias1` / `bias2` | 可选，FP16 / FP32 / INT32 |
| 量化参数 | `scale` / `offset` / `deq_scale1` / `deq_scale2`（量化）；`antiquant_scale1/2` / `antiquant_offset1/2`（伪量化） |
| 输出 `y` | shape 与 `x` 相同（`ffn_infershape.cpp:29`），FP16 / BF16 |
| 属性 | `activation`（必填：`fastgelu` / `relu` / `silu` / `gelu` / `geglu` / `swiglu` / `reglu`）、`inner_precise`（0 = 高精度，默认；1 = 高性能）、`output_dtype`（仅 INT8 输入时生效）、`tokens_index_flag` |

关键约束（README"约束说明"）：所有场景需满足 $K1 = N2$、$K1 < 65536$、$K2 < 65536$；`gelu/fastgelu/relu/silu` 要求 $N1 = K2$；`geglu/swiglu/reglu` 要求 $N1 = 2 \times K2$ 且仅支持无专家的 FP16 高性能场景；M 轴按 32 字节对齐后必须小于 INT32 最大值（`ffn_tiling.cpp:413-419` 在 `GetBs()` 里检查）。

### 1.2 数学定义

非量化场景（README 原文公式）：

$$ y = \mathrm{activation}(x \cdot W_1 + b_1) \cdot W_2 + b_2 $$

记 $x$ 为 $[M, K_1]$，$W_1$ 为 $[K_1, N_1]$，$W_2$ 为 $[K_2, N_2]$，则约束 $N_1 = K_2$、$K_1 = N_2$ 保证 $y$ 与 $x$ 同 shape。两次矩阵乘的计算量各为 $M \cdot N_1 \cdot K_1$ 和 $M \cdot N_2 \cdot N_1$ 次乘加——因为 $K_1 = N_2$，**两次 MatMul 的计算量完全相等**，这一点后面决定了它们可以共用同一个 MatMul 对象（§3.2 的 tiling key 2000）。

**FFN 与 MoeFFN 的区别只有一处**：$W_1$、$W_2$、$b_1$、$b_2$ 是否多出一个专家维 $E$。MoeFFN 把 $M$ 个 token 按专家切成 $E$ 段，第 $e$ 段的 $m_e$ 个 token 只乘第 $e$ 个专家的权重：

$$ y_e = \mathrm{activation}(x_e \cdot W_1[e] + b_1[e]) \cdot W_2[e] + b_2[e], \quad \sum_{e} m_e = M $$

`ffn_tiling.cpp:761-784` 的注释把这两种结构画得很清楚：有专家时 `x(M,K1) weight1(E,K1,N1) bias1(E,N1) → MM1(M,N1) → active → MM2(M,N2)`，无专家时去掉 E 维即可。

对工程实现影响最大的一个设计是：**每专家的 token 数不在 Host 侧**。`expert_tokens` 是 Device 张量，tiling 阶段只知道专家个数 $E$（`GetInputShape()` 里 `expertNum = weight1.dim(0)`，`ffn_tiling.cpp:551`），并不知道每个专家分到多少 token。于是 tiling 只能按最坏情况 `maxTokens = bs` 规划（`UpdateMaxTokens()`，`ffn_tiling.cpp:424-431`），真正的分核推迟到 kernel 里读出 token 数再做（§4.3 的 `KernelTiling()`）。这就是为什么 FFN 的 tiling 结构体里既有 Host 算好的 `TCubeTiling`，又有设备侧重算 `singleM/singleN` 的逻辑。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：FFN 与 MoeFFN 不是两个算子，而是同一个 kernel 的两种输入形态。Host 侧 tiling 对两者几乎一视同仁——都按 <code>maxTokens = bs</code> 规划；真正的差别（按专家分核、专家并行）全部在 kernel 读出 <code>expert_tokens</code> 之后才发生。读 MoE 相关算子时，"哪些决策在 Host、哪些推迟到 Device"是第一个要问的问题。
</div>

### 1.3 贯穿全文的 shape 例子

取 `tokens = 1024, hidden = 1024, intermediate = 4096`，FP16，无专家，`activation = gelu`，`inner_precise = 1`（高性能路径，§3.2 会说明为什么先讲它）。对照 §1.2 的符号：

<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:8px 0;">
  <span style="background:#e3f2fd;padding:6px 10px;border-radius:4px;">x : [M=1024, K1=1024] · 2 MB</span>
  <span style="background:#e8f5e9;padding:6px 10px;border-radius:4px;">W1 : [K1=1024, N1=4096] · 8 MB</span>
  <span style="background:#fff3e0;padding:6px 10px;border-radius:4px;">MM1 结果 : [1024, 4096] · 8 MB（写 workspace）</span>
</div>
<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:8px 0;">
  <span style="background:#fff3e0;padding:6px 10px;border-radius:4px;">激活后 : [1024, K2=4096] · 8 MB（写 workspace）</span>
  <span style="background:#e8f5e9;padding:6px 10px;border-radius:4px;">W2 : [K2=4096, N2=1024] · 8 MB</span>
  <span style="background:#fce4ec;padding:6px 10px;border-radius:4px;">y : [1024, 1024] · 2 MB</span>
</div>

字节数按 FP16 每元素 2 字节算：$x = 1024 \times 1024 \times 2 = 2\,\mathrm{MB}$，$W_1 = W_2 = 1024 \times 4096 \times 2 = 8\,\mathrm{MB}$。两次 MatMul 的乘加次数均为 $1024 \times 4096 \times 1024 = 2^{32} \approx 4.29\,\mathrm{G}$，合计约 $17.2\,\mathrm{GFLOP}$。

平台参数取 `docs/FFN算子设计介绍.md` §3 给出的例子：**20 个 AICore，L0A/L0B 各 64 KB，L0C 128 KB**；UB 192 KB、L1 512 KB 为该文档 §3.2 表格注释提到的 UB 大小和 A3 的 L1 容量（实际值由 `TilingPrepareForFFN()` 在运行时通过 `GetCoreMemSize()` 读取，`ffn_tiling.cpp:2012-2016`）。

## 2. 工程结构

### 2.1 目录结构

```text
ffn/ffn/
├── README.md                          # 产品支持、公式、参数表、约束
├── docs/FFN算子设计介绍.md              # 设计文档：场景划分、tiling 思路、UB 分配表、流水并行
├── docs/aclnnFFN.md / aclnnFFNV2.md / aclnnFFNV3.md   # 三个版本的 aclnn 接口文档（含 _en）
├── op_host/
│   ├── ffn_def.cpp                    # OpDef：13 个输入/输出的 dtype 组合、4 个属性、按 SoC 注册
│   ├── ffn_infershape.cpp             # 输出 shape = x 的 shape；INT8 输入时按 output_dtype 定 y 的类型
│   ├── ffn_tiling.h                   # TilingData 结构体：FFNBaseParams / FFNSingleCoreParams / 两个 TCubeTiling
│   ├── ffn_tiling.cpp                 # 2020 行：tiling 主逻辑、MatmulApiTiling、key 选择、workspace 计算
│   ├── fallback_ffn.cpp               # 非融合回退实现
│   └── op_api/aclnn_ffn.cpp/.h, aclnn_ffn_v2.h, aclnn_ffn_v3.h   # aclnn 三版接口
├── op_kernel/
│   ├── ffn.cpp                        # kernel 入口，按 tiling key 分发到 7 个模板类
│   ├── ffn.h                          # 公共常量、MNConfig、ExpertParallInfo、KernelTiling()、GetUbTokens()
│   ├── ffn_base.h                     # FFNBase：Init / MM1Compute / Elewise1 / MM2Compute / ProcessNormal
│   ├── ffn_high_performence.h         # FFNHighPerformence（key 0 / 2000）：薄封装，Process 直接调 base
│   ├── ffn_high_precision.h           # FFNHighPrecision（key 3 / 7）：同上，多一个 n1==0 的分支条件
│   ├── ffn_quant.h                    # FFNQuant（key 1 / 11 / 13 / 14 / 2001 / 2002）
│   ├── ffn_antiquant.h / ffn_antiquant_msd.h   # FFNAntiQuant（key 6 / 12 / 15）
│   ├── ffn_glu.h / ffn_glu.cpp        # FFNGlu（key 2）
│   └── ffn_nonquant_nz.h              # 非 220 架构（310P）的 NZ 格式实现
├── examples/test_aclnn_ffn.cpp        # aclnnFFNV3 端到端示例
└── tests/
    ├── utest/ts_ffn_tiling.cpp        # tiling UT：16 个用例，断言 tiling key
    ├── utest/ts_ffn_kernel.cpp        # kernel UT：在 910B3 上跑并与 golden 比对
    ├── utest_aclnn/ts_aclnn_ffn.cpp   # aclnn 接口层 UT
    └── comm/                          # 三层 UT 共用的 FFNCase / FFNParam / aclnn_ffn_case
```

### 2.2 调用链路

```mermaid
flowchart TD
    A["用户代码 examples/test_aclnn_ffn.cpp"] --> B["aclnnFFNV3GetWorkspaceSize(...)
op_host/op_api/aclnn_ffn.cpp"]
    B --> C["CheckParam: dtype / shape / 量化参数互斥检查"]
    C --> D["框架触发 InferShapeFFN
ffn_infershape.cpp"]
    D --> E["TilingPrepareForFFN: 读核数 / UB / L1 / L0 尺寸"]
    E --> F["TilingFFN → FFNTiling::RunFusionKernelTiling
ffn_tiling.cpp"]
    F --> G["CalMM1/MM2 baseM baseN baseK
MatmulApiTiling.GetTiling"]
    G --> H["SelectTilingKey → SetTilingKey
SetBlockDim / workspace 大小"]
    H --> I["框架启动 kernel: blockDim 个 AIC + AIV"]
    I --> J["op_kernel/ffn.cpp: GET_TILING_DATA
TILING_KEY_IS 分发"]
    J --> K["FFNHighPerformence::Init → Process
ffn_base.h"]
    K --> L["MM1 (Cube) → Elewise (Vector) → MM2 (Cube)"]
```

和 RoPE 相比，链路的前半段（aclnn → op_api → Infershape → Tiling）完全一样，差别集中在两处：tiling 里要为两个 MatMul 各算一份 `TCubeTiling`，以及 kernel 的任务类型从纯向量核变成了 **Cube + Vector 混合核**。

### 2.3 Host 与 Device 的契约：TilingData + TilingKey

`ffn_tiling.h:25-60` 定义了 FFN 的 TilingData，它由四个结构体拼成：

```cpp
// ffn/ffn/op_host/ffn_tiling.h:25-60（节选）
BEGIN_TILING_DATA_DEF(FFNBaseParams)
TILING_DATA_FIELD_DEF(uint32_t, totalTokens);      // 折叠后的 M
TILING_DATA_FIELD_DEF(uint32_t, k1);
TILING_DATA_FIELD_DEF(uint32_t, n1);
TILING_DATA_FIELD_DEF(uint32_t, n2);
TILING_DATA_FIELD_DEF(uint32_t, expertNum);
TILING_DATA_FIELD_DEF(uint32_t, maxTokens);         // 单专家 token 上限（无专家时 = M）
TILING_DATA_FIELD_DEF(uint32_t, coreNum);           // AIC 数
TILING_DATA_FIELD_DEF(uint32_t, activeType);
TILING_DATA_FIELD_DEF(uint64_t, workspace1Size);    // MM1 结果 / 激活结果
TILING_DATA_FIELD_DEF(uint64_t, workspace2Size);
TILING_DATA_FIELD_DEF(uint32_t, syncWorkspaceSize); // 核间同步用的 flag 空间
// ... dataTypeSize / scale1GroupNum / scale2GroupNum / tokensIndexFlag
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(FFNSingleCoreParams)
TILING_DATA_FIELD_DEF(uint32_t, baseM1);            // Vector 侧一次处理的行数
TILING_DATA_FIELD_DEF(uint32_t, baseN1);            // Vector 侧一次处理的列数
TILING_DATA_FIELD_DEF(uint32_t, baseN2);
TILING_DATA_FIELD_DEF(uint32_t, ubCalSize);         // 每块 UB 的字节数
TILING_DATA_FIELD_DEF(uint32_t, ubRestBytes);       // 剩余 UB（给高阶 API 当临时空间）
TILING_DATA_FIELD_DEF(uint32_t, mm1ResUbSize);      // MM1 在 UB 中的元素数
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(FFNTilingData)
TILING_DATA_FIELD_DEF_STRUCT(FFNSingleCoreParams, ffnSingleCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm1TilingData);   // 第一个 MatMul 的完整 tiling
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm2TilingData);   // 第二个 MatMul 的完整 tiling
TILING_DATA_FIELD_DEF_STRUCT(FFNBaseParams, ffnBaseParams);
END_TILING_DATA_DEF;
```

两个 `TCubeTiling` 是 CANN MatMul 高阶 API 的标准 tiling 结构（含 `M/N/K`、`singleCoreM/N`、`baseM/baseN/baseK`、`depthA1/depthB1`、`stepKa/stepKb` 等），由 `MatmulApiTiling::GetTiling()` 生成后，FFN 再用自己算的值覆盖 `baseM/baseN/baseK/stepKa/stepKb/depthA1/depthB1`（§3.3）。

**Tiling key 的编码规则**（`ffn_tiling.cpp:49-61`）与 RoPE 的"千位分段"不同，FFN 用的是一张**平铺的枚举表 + 一个"单 MatMul"特征位**：

| key | 含义 | 入口中的实现类（`ffn.cpp`） | 任务类型 |
|---|---|---|---|
| 0 | FP16 两次 MatMul，高性能（`inner_precise=1`） | `FFNHighPerformence<half>` | `MIX_AIC_1_1` |
| 2000 | 同上，但两个 MatMul 的 baseM/N/K 完全相同，**共用一个 MatMul 对象** | `FFNHighPerformence<half>`（单 mm） | `MIX_AIC_1_1` |
| 3 | FP16 高精度（`inner_precise=0`，默认） | `FFNHighPrecision<half, ..., float, half, half>` | 默认 `MIX_AIC_1_2` |
| 7 | BF16 高精度 | `FFNHighPrecision<bfloat16_t, ..., float, bfloat16_t, float>` | 默认 |
| 1 / 2001 / 2002 | INT8 量化（per-tensor scale）/ 单 MatMul / 单 MatMul + stepN=2 | `FFNQuant<...>` | 默认 |
| 11 / 13 / 14 | 量化变体：输出 BF16 / deqScale 为 FP32 / per-channel scale | `FFNQuant<...>` | 默认 |
| 6 / 12 / 15 | 伪量化 per-channel / per-group / MSD | `FFNAntiQuant` / `FFNAntiQuantMSD` | 15 用 `MIX_AIC_1_1` |
| 2 | GLU 类激活（geglu/swiglu/reglu） | `FFNGlu<half>` | 默认 |

特征位的加法在 `FFNSetTilingKey()`（`ffn_tiling.cpp:1913-1935`）：只有 key 为 0 或 1 时才检查 `mm1.baseM == mm2.baseM && mm1.baseN == mm2.baseN && mm1.baseK == mm2.baseK`，三者全等则 `key += ONE_MATMUL (2000)`。

## 3. Host 侧：Tiling 设计

### 3.1 算子定义（def.cpp 节选）

`ffn_def.cpp` 用 `DataType({...})` 列表按**列**声明每种 dtype 组合，所有输入/输出的列表长度一致（10 列 = 10 种组合）。节选属性与注册部分：

```cpp
// ffn/ffn/op_host/ffn_def.cpp:142-164（节选）
this->Attr("activation").AttrType(REQUIRED).String();
this->Attr("inner_precise").AttrType(OPTIONAL).Int(0); // 0: high precision, default value; 1: high performance
this->Attr("output_dtype").AttrType(OPTIONAL).Int(-1); // -1: fp16; 0: fp16; 1: bf16; only use when the input dtype is int8
this->Attr("tokens_index_flag").AttrType(OPTIONAL).Bool(false); // false: values in expert tokens are counts, default; true: values therein are indices

OpAICoreConfig aicoreConfig;
aicoreConfig.DynamicCompileStaticFlag(true)
    .DynamicFormatFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .NeedCheckSupportFlag(false)
    .PrecisionReduceFlag(true)
    // ...
this->AICore().AddConfig("ascend910b", aicoreConfig);
this->AICore().AddConfig("ascend910_93", aicoreConfig);
```

和 RoPE 不同的是没有 `.AutoContiguous()`——连续性由 op_api 层的 `InputsContiguousAndTransFormat()` 处理（`aclnn_ffn.cpp:776`）。`tokens_index_flag` 的含义：`expert_tokens` 里存的是每专家 token **数**（默认）还是累积**索引**；若是索引，kernel 会在 UB 里把它差分成计数（`TokensIndicesToValues()`，`ffn.h:248-256`）。

### 3.2 Tiling 模板划分表：触发条件 → tiling key → 实现类

Host 侧选择路径的决策树在 `SelectTilingKey()`（`ffn_tiling.cpp:1883-1911`），按下面的优先级判定：

```cpp
// ffn/ffn/op_host/ffn_tiling.cpp:1883-1911
uint64_t FFNTiling::SelectTilingKey() const
{
    if (xDataType == ge::DT_INT8 && weight1Dtype == ge::DT_INT8) {
        return SelectQuantTilingKey();          // 1 / 11 / 13 / 14，由 scale 形状与 y 的 dtype 细分
    }
    if (xDataType == ge::DT_BF16 && (weight1Dtype == ge::DT_BF16 || n1 == 0)) {
        return HIGH_PRECISION_BF16_KEY;         // 7
    }
    if (n1 == 0) {
        return HIGH_PERFORMANCE_KEY;            // 0：N1=0 的退化场景（只剩 bias2）
    }
    if (isMsdCase) {
        return ANTI_QUANT_MSD_KEY;              // 15
    }
    if ((xDataType == ge::DT_BF16 || xDataType == ge::DT_FLOAT16) &&
        (weight1Dtype == ge::DT_INT8 || weight1Dtype == ge::DT_INT4)) {
        if (isPerGroup == false) {
            return ANTI_QUANT_KEY;              // 6
        }
        return ANTI_QUANT_PERGROUP_KEY;         // 12
    }
    if (innerPrecise == HIGH_PRECISION) {
        return HIGH_PRECISION_KEY;              // 3
    }
    return HIGH_PERFORMANCE_KEY;                // 0
}
```

GLU 类激活在更早的 `RunFusionKernelTiling()` 里就被截走（`activeType >= GEGLU` 时直接走 `FFNGlu()` 并 `SetTilingKey(2)`，`ffn_tiling.cpp:677-683`）。

**高精度与高性能的差别**（设计文档 §2.1）：高性能路径 MM1 的 C 矩阵、激活的输入输出全是 FP16；高精度路径 MM1 输出 FP32、激活在 FP32 上算、再 `Cast` 成 FP16 写回 workspace。对 §1.3 的 shape，两条路径的 Cube 侧 baseM/N/K 完全一样（都由 L0 容量决定），差别只在 UB 分份和 workspace 大小（§3.3、§3.4）。本文以高性能路径为主线。

### 3.3 用 §1.3 的 shape 算一遍 tiling

进入 `RunFusionKernelTiling()` 后，`TilingWithDifferentKN()` 判断本例走"性能分支"`TilingCalcAndSetting()`（条件：$k_1 > 128\,\mathrm{KB}/(128 \times 2) = 512$ 且 $n_1 > 256 \times 20 / 4 = 1280$，本例 1024 与 4096 都满足，`ffn_tiling.cpp:620-623`）。该分支先算 Cube 的 baseM/N/K，再算 Vector 的 baseM。

**第一步：Cube 侧 baseN / baseK / baseM**（`CalMM1TilingBaseMNK()`，`ffn_tiling.cpp:1046-1101`）。三个值的推导顺序是 baseN → baseK → baseM，每一步都对应一个 L0 约束：

```cpp
// ffn/ffn/op_host/ffn_tiling.cpp:1051-1073（节选，注释为原文）
uint32_t baseN = BEST_BASEN;                                          // 256
// calculate baseK in considering l0B double buffer, so divide 2
baseK1_ = (platInfo.l0BSize / CONSTANT_TWO) / (baseN * xDataTypeSize);
baseK1_ = SixteenAlign(baseK1_);                                      // align down
// ...
uint32_t maxBaseM = platInfo.l0CSize / (baseN * FP32_DATATYPE_SIZE);
// calculate baseM in considering l0A double buffer, so divide 2
baseM1_ = std::min<uint32_t>((platInfo.l0ASize / CONSTANT_TWO) / (baseK1_ * xDataTypeSize), maxBaseM);
if (maxTokens <= TINY_TOKEN_BOUND) {       // 16
    baseM1_ = TINY_TOKEN_BOUND;
} else if (maxTokens <= SMALL_TOKEN_BOUND) { // 64
    baseM1_ = SMALL_TOKEN_BOUND;
}
baseM1_ = SixteenAlign(baseM1_);
```

代入本例（FP16，`xDataTypeSize = 2`）：

| 量 | 算式 | 结果 | 约束来源 |
|---|---|---|---|
| baseN | 常量 `BEST_BASEN` | **256** | `ffn_tiling.cpp:116` |
| baseK | $(64\,\mathrm{KB} / 2) / (256 \times 2) = 32768 / 512$ | **64** | L0B 双缓冲：$256 \times 64 \times 2 = 32\,\mathrm{KB}$ × 2 = 64 KB |
| baseM 上限 1 | $(64\,\mathrm{KB} / 2) / (64 \times 2) = 32768 / 128$ | 256 | L0A 双缓冲 |
| baseM 上限 2 | $128\,\mathrm{KB} / (256 \times 4) = 131072 / 1024$ | **128** | L0C 存 FP32：$128 \times 256 \times 4 = 128\,\mathrm{KB}$ |
| baseM | $\min(256, 128)$ | **128** | 取两者较小 |

这正好得到设计文档 §3.1 所说的最优组合 **128 / 64 / 256**（baseM / baseK / baseN），而且文档给出的理由就是上面三条不等式：$baseM \cdot baseN \cdot 4 < 128\,\mathrm{KB}$、$baseM \cdot baseK \cdot 2 < 32\,\mathrm{KB}$、$baseK \cdot baseN \cdot 2 < 32\,\mathrm{KB}$。MM2 走 `CalMM2TilingBaseMNK()`（`ffn_tiling.cpp:1129-1162`），公式完全一样，得到 **baseM=128, baseN=256, baseK=64**。

<div style="border-left:4px solid #43a047;background:#f1f8e9;padding:8px 12px;margin:10px 0;">
<b>关键结论</b>：Cube 侧的 baseM/baseN/baseK 不是搜索出来的，而是由三块 L0 的容量<b>反推</b>出来的——先定 baseN=256，L0B 决定 baseK=64，再由 L0A 和 L0C 取小得到 baseM=128。换一块 L0 更大的芯片，这三个数会自动变大；换 INT8（<code>xDataTypeSize=1</code>）baseK 会翻倍到 128。tiling 代码里每一个 <code>/ CONSTANT_TWO</code> 都对应一处双缓冲，每一处 <code>FP32_DATATYPE_SIZE</code> 都对应 L0C 里以 FP32 累加的事实。
</div>

**L1 的切分**在 `FFNCalMMStep()`（`ffn_tiling.cpp:1177-1221`）：A 矩阵和 B 矩阵在 L1 里各分一块，每块再开双缓冲（`depthA1 = stepKa << 1`）：

```cpp
// ffn/ffn/op_host/ffn_tiling.cpp:1190-1203（节选）
uint32_t mmStepKa = (bestL1Part1 >> 1) / (baseM * baseK * xDataTypeSize);   // 160KB/2 ÷ (128×64×2) = 5
uint32_t mmStepKb = (bestL1Part2 >> static_cast<uint32_t>(divTwo)) / (baseN * baseK * xDataTypeSize); // 128KB ÷ (256×64×2) = 4
if (mmStepKa > mmStepKb) {
    mmStepKa = mmStepKa / mmStepKb * mmStepKb;                               // 对齐成 4
} // ...
uint32_t mmDepthA1 = mmStepKa << 1;    // 8
uint32_t mmDepthB1 = mmStepKb << 1;    // 8
```

于是 L1 占用 = $8 \times (128 \times 64 \times 2) + 8 \times (256 \times 64 \times 2) = 128\,\mathrm{KB} + 256\,\mathrm{KB} = 384\,\mathrm{KB} \le 512\,\mathrm{KB}$。

**第二步：Vector 侧 baseM**。激活函数在 UB 里一次处理 $baseM_1 \times baseN_1$ 个元素，`baseN1 = 256` 与 Cube 对齐，`baseM1` 由 UB 分份决定（`FFNSetUbDivideBlk()` + `FFNCalUbSize()`，`ffn_tiling.cpp:817-878`）。高性能 FP16 路径的份数是 `UB_PEFORMENCE_BLOCK_NUM_FP16 = 8` 份、其中 IO 占 `UB_PEFORMENCE_IO_USED_BLOCK_FP16 = 4` 份（输入 2 + 输出 2）：

- `ubSize_` = 192 KB − 32 B（给 expert_tokens 预留，`ffn_tiling.cpp:607`）= **196576 B**
- `ubCalSize` = $196576 / 8 = 24572$，按 4 KB 向下对齐 → **20480 B（20 KB）**
- `ubRestBytes` = $196576 - 20480 \times 4$ = **114656 B（112 KB）**，全部给 `ubTemp` 当高阶 API 的临时空间
- Vector baseM = $20480 / 256 = 80$，再要求能整除 Cube baseM：$80/16 = 5$ 与 $128/16 = 8$ 不互整，向下找到 $64$ → **baseM1 = 64**

最后 Cube 侧还要验证一遍：`FFNSetMM1Tiling()` 调 `MatmulApiTiling::GetTiling()` 生成标准 tiling 后，用上面算的 `baseM1_/baseN1/baseK1_` 覆盖，并把 `dbL0C` 设为 1（关闭 L0C 双缓冲，因为 L0C 已经被一个 128×256 的 FP32 块占满，`ffn_tiling.cpp:1254`）。

**第三步：多核怎么切 M/N**。Host 只给出 baseM/baseN，真正的"哪个核算哪一块"由设备侧 `KernelTiling()`（`ffn.h:303-351`）在 kernel 里算——因为 M 要用运行时才知道的 token 数。对无专家的本例，`MM1Process()` 传入 `m = 1024, n = 4096, baseM = 128, baseN = 256, coreNum = 20`：

```cpp
// ffn/ffn/op_kernel/ffn.h:305-318（节选）
uint32_t maxNLoops = Ceil(mnConfig.n, mnConfig.baseN);                 // 4096/256 = 16
uint32_t maxMLoops = Ceil(mnConfig.m, mnConfig.baseM);                 // 1024/128 = 8
uint32_t curNLoops = Min(maxNLoops, mnConfig.coreNum);                 // min(16, 20) = 16
uint32_t curMLoops = Min(maxMLoops, mnConfig.coreNum / curNLoops);     // min(8, 1) = 1
uint32_t curSingleN = AlignUp(Ceil(mnConfig.n, curNLoops), mnConfig.baseN);  // 256
uint32_t curSingleM = AlignUp<CUBE_BASE_ALIGN_FACTOR>(Ceil(mnConfig.m, curMLoops)); // 1024
// ... 随后在 while 循环里尝试减少 N 的份数、增加 M 的份数，选"单核计算量最小"的方案
```

循环的取舍标准是 `curSingleN * curSingleM`（单核一个基础块的面积）最小、且核数乘积不超过 20。手算各轮：

| 尝试 | N 份数 × M 份数 | singleN × singleM | 单核块面积 | 是否采用 |
|---|---|---|---|---|
| 初始 | 16 × 1 | 256 × 1024 | 262144 | 作为基准 |
| 第 1 轮 | 8 × 2 | 512 × 512 | 262144 | 面积相同但 `singleM + singleN` 更小 → **采用** |
| 第 2 轮 | 6 × 3 | 768 × 352 | 270336 | 更大，放弃 |
| 第 3 轮 | 4 × 5 | 1024 × 208 | 212992 | 更小 → **采用** |
| 第 4 轮 | 3 × 6 | 1536 × 176 | 270336 | 放弃 |
| 第 5 轮 | 2 × 8 | 2048 × 128 | 262144 | 放弃 |
| 第 6 轮 | 1 × 8 | 4096 × 128 | 524288 | 核数 ≤ 10，退出循环 |

最终 MM1 切成 **5 (M) × 4 (N) = 20 块**，每核 `singleM = 208, singleN = 1024`。同理 MM2（$n_2 = 1024$）切成 **5 × 4 = 20 块**，每核 `singleM = 208, singleN = 256`。

<div style="display:grid;grid-template-columns:repeat(4,72px);gap:4px;margin:10px 0;width:max-content;">
  <div style="background:#e8f5e9;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核0<br>208×1024</div>
  <div style="background:#e8f5e9;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核1<br>208×1024</div>
  <div style="background:#e8f5e9;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核2<br>208×1024</div>
  <div style="background:#e8f5e9;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核3<br>208×1024</div>
  <div style="background:#fff3e0;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核4<br>208×1024</div>
  <div style="background:#fff3e0;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核5<br>208×1024</div>
  <div style="background:#fff3e0;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核6<br>208×1024</div>
  <div style="background:#fff3e0;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核7<br>208×1024</div>
  <div style="background:#e3f2fd;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核8<br>208×1024</div>
  <div style="background:#e3f2fd;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核9<br>208×1024</div>
  <div style="background:#e3f2fd;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核10<br>208×1024</div>
  <div style="background:#e3f2fd;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核11<br>208×1024</div>
  <div style="background:#fce4ec;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核12<br>208×1024</div>
  <div style="background:#fce4ec;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核13<br>208×1024</div>
  <div style="background:#fce4ec;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核14<br>208×1024</div>
  <div style="background:#fce4ec;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核15<br>208×1024</div>
  <div style="background:#f3e5f5;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核16<br>176×1024</div>
  <div style="background:#f3e5f5;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核17<br>176×1024</div>
  <div style="background:#f3e5f5;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核18<br>176×1024</div>
  <div style="background:#f3e5f5;padding:14px 6px;text-align:center;border-radius:4px;font-size:12px;">核19<br>176×1024</div>
</div>
<div style="font-size:12px;color:#555;margin:-4px 0 8px;">MM1 的 1024 × 4096 输出按 M 分 5 组（4 × 208 + 176）、N 分 4 组（1024），共 20 个核。每核内部再按 Cube 的 128 × 256 基础块循环。</div>

每核 MM1 的基础块数：$\lceil 208 / 128 \rceil \times \lceil 1024 / 256 \rceil = 2 \times 4 = 8$ 块（128×256 的块，M 方向最后一块只有 80 行）。20 个核合计 $20 \times 8 = 160$ 块，每块计算 $128 \times 256 \times 1024$ 次乘加，K 方向按 baseK=64 分成 16 次累加。

把结果汇总成表：

| 项目 | MM1 | MM2 |
|---|---|---|
| 数学形状（M × N × K） | 1024 × 4096 × 1024 | 1024 × 1024 × 4096 |
| Cube baseM / baseN / baseK | 128 / 256 / 64 | 128 / 256 / 64 |
| L0A / L0B / L0C 占用 | 32 KB / 64 KB / 128 KB | 同左 |
| L1 depthA1 / depthB1 / 合计 | 8 / 8 / 384 KB | 同左 |
| 核切分（M × N） | 5 × 4 = 20 核 | 5 × 4 = 20 核 |
| 每核 singleM × singleN | 208 × 1024 | 208 × 256 |
| 每核基础块数（128×256） | 8 | 2 |
| 每核读入 | x 208×1024×2 = 416 KB，W1 1024×1024×2 = 2 MB | 激活结果 208×4096×2 = 1.6 MB，W2 4096×256×2 = 2 MB |
| 每核写出 | 208×1024×2 = 416 KB → workspace1 | 208×256×2 = 104 KB → y |
| Vector baseM1 × baseN1 | 64 × 256 | — |
| 每核激活 tile 数 | ⌈208/64⌉ × ⌈1024/256⌉ = 4 × 4 = 16 | — |

### 3.4 workspace 大小

FFN 必须在 GM 上开 workspace，因为 Cube 的结果要先给 Vector 做激活、再喂给第二个 Cube（§4.2）。`FFNSetTilingData()`（`ffn_tiling.cpp:1937-1988`）：

```cpp
// ffn/ffn/op_host/ffn_tiling.cpp:1950-1970（节选）
uint64_t workspace1Tokens = static_cast<uint64_t>(maxTokens);
uint64_t workspace1Size = 0;
if (is310P) {
    workspace1Size = 0;
} else if (key == HIGH_PRECISION_KEY || key == HIGH_PRECISION_BF16_KEY || isQuantBf16 || /* bf16 伪量化 */) {
    workspace1Size = uint64_t(workspace1Tokens) * n1 * sizeof(float);      // MM1 输出 FP32
} else {
    workspace1Size = uint64_t(workspace1Tokens) * n1 * HALF_DATA_SIZE;     // MM1 输出 FP16
}
uint64_t workspace2Size = uint64_t(workspace1Tokens) * n1 * xDataTypeSize; // 激活结果，与 x 同类型
// ...
auto syncWorkspaceSize = (aicNum << 1) * 32;
// ...
workspaces[0] = workspace1Size + workspace2Size + syncWorkspaceSize + SYS_WORKSPACE_SIZE;
```

对本例（高性能路径，key = 2000）：

| 组成 | 算式 | 大小 |
|---|---|---|
| workspace1（MM1 结果，FP16） | $1024 \times 4096 \times 2$ | 8 MB |
| workspace2（激活结果，FP16） | $1024 \times 4096 \times 2$ | 8 MB |
| syncWorkspace（核间同步 flag） | $(20 \times 2) \times 32$ | 1280 B |
| 系统预留 `SYS_WORKSPACE_SIZE` | 常量 $16 \times 1024 \times 1024$ | 16 MB |
| **合计 `workspaces[0]`** | | **33,555,712 B ≈ 32 MB** |

注意 workspace 按 **maxTokens** 而不是实际 token 数分配——有专家时 `maxTokens = bs`，所以 workspace 能容纳"所有 token 都落在同一个专家"的极端情况。若走默认的高精度路径（key = 3），workspace1 变成 FP32 的 $1024 \times 4096 \times 4 = 16\,\mathrm{MB}$，合计 40 MB。

## 4. Device 侧：Kernel 设计

### 4.1 kernel 入口与按 key 分发

```cpp
// ffn/ffn/op_kernel/ffn.cpp:91-128（节选）
extern "C" __global__ __aicore__ void ffn(__gm__ uint8_t *x, __gm__ uint8_t *weight1, __gm__ uint8_t *weight2,
    __gm__ uint8_t *expertTokens, __gm__ uint8_t *bias1, __gm__ uint8_t *bias2,
    __gm__ uint8_t *scale, __gm__ uint8_t *offset, __gm__ uint8_t *deqScale1, __gm__ uint8_t *deqScale2,
    __gm__ uint8_t *antiquant_scale1, __gm__ uint8_t *antiquant_scale2, __gm__ uint8_t *antiquant_offset1,
    __gm__ uint8_t *antiquant_offset2, __gm__ uint8_t *y, __gm__ uint8_t *workSpace, __gm__ uint8_t *tiling)
{
    TPipe tPipe;
    GET_TILING_DATA(tiling_data, tiling);
    const FFNTilingData *__restrict ffn_tiling_data = &tiling_data;
    const TCubeTiling *__restrict mm1Tiling = &(ffn_tiling_data->mm1TilingData);
    const TCubeTiling *__restrict mm2Tiling = &(ffn_tiling_data->mm2TilingData);
    __gm__ uint8_t *user1 = GetUserWorkspace(workSpace);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);     // 默认：1 个 Cube 配 2 个 Vector 子块

    if (TILING_KEY_IS(2000)) { // One matmul, float16
        KERNEL_TASK_TYPE(2000, KERNEL_TYPE_MIX_AIC_1_1);  // FP16 路径改为 1 Cube 配 1 Vector
        using mt = mmType<half, CubeFormat::ND, CubeFormat::ND>;
        mt::MT mm;                                        // 只构造一个 MatMul 对象
        const TCubeTiling *__restrict mmTiling = mm1Tiling->isBias ? mm1Tiling : mm2Tiling;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), mm, mmTiling);
        FFNHighPerformence<half, mt> op(mm, mm);          // 两次 MatMul 共用它
        op.Init(x, weight1, weight2, expertTokens, bias1, bias2, y, user1, ffn_tiling_data, &tPipe);
        op.Process();
    } else if (TILING_KEY_IS(0)) { // Two matmul, float16
        // ... 构造 mm1、mm2 两个对象，其余相同
    } else if (TILING_KEY_IS(3)) { // high precision
        using mt1 = mmWNDType<half, float>;               // MM1 的 C 为 FP32
        // ...
        FFNHighPrecision<half, mt1, mt2, float, half, half> op(mm1, mm2);
        // ...
    } // ... key 1 / 2001 / 2002 / 2 / 6 / 12 / 7 / 11 / 15 / 13 / 14
}
```

三个与 RoPE 入口不同的地方：① `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` 声明这是混合核，每个 block 含 1 个 Cube 和 2 个 Vector 子块，FP16 路径再用 `KERNEL_TASK_TYPE(2000, MIX_AIC_1_1)` 改成 1:1；② `REGIST_MATMUL_OBJ` 把 MatMul 对象注册到 `TPipe`，这是使用 MatMul 高阶 API 的固定写法；③ 本例的 key 恰好是 2000——因为 MM1 和 MM2 的 baseM/N/K 都是 128/256/64，Host 判定两者可以共用一个 MatMul 对象，省一份 L1/L0 的描述开销。

### 4.2 数据流

```mermaid
flowchart LR
    subgraph GM["GM 全局内存"]
        X["x [1024,1024]"]
        W1["weight1 [1024,4096]"]
        WS1["workspace1 [1024,4096]"]
        WS2["workspace2 [1024,4096]"]
        W2["weight2 [4096,1024]"]
        Y["y [1024,1024]"]
    end
    subgraph C1["Cube 侧 MM1"]
        L1A["L1: A 128KB + B 256KB"]
        L0["L0A 32KB / L0B 64KB / L0C 128KB"]
    end
    subgraph V["Vector 侧 激活"]
        UB["UB: in 40KB + out 40KB + temp 112KB"]
    end
    subgraph C2["Cube 侧 MM2"]
        L1B["L1 / L0 同 MM1"]
    end
    X -->|"MTE2 搬入"| L1A
    W1 -->|"MTE2 搬入"| L1A
    L1A --> L0
    L0 -->|"MTE3 写出"| WS1
    WS1 -->|"DataCopyPad 到 UB"| UB
    UB -->|"Gelu / Relu / Silu / FasterGelu"| UB
    UB -->|"DataCopyPad 写回"| WS2
    WS2 -->|"MTE2 搬入"| L1B
    W2 -->|"MTE2 搬入"| L1B
    L1B --> Y
```

和 RoPE 的"GM → UB → Vector → GM"相比，多出来的部分是 **Cube 这一侧的 L1 → L0 → L0C 三级流水**，以及 **Cube 与 Vector 之间必须经过 GM workspace**——Cube 的输出 L0C 不能直接被 Vector 读，Vector 的输出 UB 也不能直接被 Cube 读，两者只能在 GM 上交接。这就是 FFN 需要 32 MB workspace 的根本原因。

<div style="border-left:4px solid #f57c00;background:#fff8e1;padding:8px 12px;margin:10px 0;">
<b>注意</b>：这条数据流意味着同一个数据块要<b>两次</b>穿越 GM——MM1 结果从 L0C 写到 workspace1（MTE3），Vector 再从 workspace1 读到 UB（MTE2），激活后写回 workspace2（MTE3），MM2 再从 workspace2 读进 L1（MTE2）。对本例每核 208×1024 的块，这是 416 KB × 4 = 1.6 MB 的额外搬运。设计文档 §4 指出瓶颈在 Cube 侧 MTE2（DDR → CubeCore），所以 tiling 的首要目标是让每字节 GM 数据在 L0 里被复用尽可能多次（§5）。
</div>

### 4.3 核心计算步骤

**步骤 0：读入专家 token 数**（`GetUbTokens()`，`ffn.h:258-278`）。无专家时直接写 `maxTokens`；有专家时把 `expert_tokens` 从 GM `DataCopy` 到一段 32 字节对齐的 UB：

```cpp
// ffn/ffn/op_kernel/ffn.h:261-276（节选）
uint32_t expertNum = tilingData->ffnBaseParams.expertNum;
TBuf<QuePosition::VECCALC> eTokens64Buf;
pipe->InitBuffer(eTokens64Buf, AlignUp<UB_BLOCK_UNIT_SIZE>(expertNum * sizeof(int64_t))); // 32-byte alignment
LocalTensor<int64_t> ubTokens = eTokens64Buf.Get<int64_t>();
if (likely(expertTokens != nullptr)) {
    expertTokensGm.SetGlobalBuffer((__gm__ int64_t *)expertTokens);
    DataCopy(ubTokens, expertTokensGm, AlignUp<EXPERT_NUM_ALIGN>(expertNum)); // 32-byte alignment
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    if (tilingData->ffnBaseParams.tokensIndexFlag) {
        TokensIndicesToValues(ubTokens, expertNum);
    }
} else {
    ubTokens.SetValue(0, static_cast<int64_t>(tilingData->ffnBaseParams.maxTokens));
}
```

**步骤 1：ProcessNormal 的五步循环**（`ffn_base.h:595-654`）。这是整个 kernel 的骨架，每个专家迭代一次：

```cpp
// ffn/ffn/op_kernel/ffn_base.h:618-653（节选）
for (uint32_t expertI(0); expertI < expertNum || mm1ExpertParallInfo.size > 0 || mm2ExpertParallInfo.size > 0;
     ++expertI) {
    tokensOffset += tokensThisLoop;
    if (likely(expertI < expertNum)) {
        tokensThisLoop = ubTokens.GetValue(expertI);      // 本专家的 token 数
        if (tokensThisLoop == 0) { continue; }
        tokens = tokensThisLoop;
    }
    // Step0: detemine expert parallalism and core number for each expert.
    ComputeExpertParallNum(expertI, tilingData->mm1TilingData.baseM, mm1ExpertParallInfo);
    ComputeExpertParallNum(expertI, tilingData->mm1TilingData.baseM, mm2ExpertParallInfo);

    // Step1: mm1
    if (mm1ExpertParallInfo.expertParallelism > 0) {
        MM1Process(mm1ExpertParallInfo, waitIterateAll, mnConfig, mm2WaitStatus, firstMM1);
        // Step2: sync
        SetFlag<HardEvent::MTE3_S>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
        SyncAll<true>();
    }
    // Step3: mm2
    if (mm2ExpertParallInfo.expertParallelism > 0) {
        MM2Process(mm2ExpertParallInfo, waitIterateAll, mnConfig, mm2WaitStatus);
    }
    // Step4: post-process ...
    mm1ExpertParallInfo.Clear(mm1ExpertParallInfo.start);
    mm2ExpertParallInfo.Clear(mm2ExpertParallInfo.start);
}
```

Step0 的 `ComputeExpertParallelNum()`（`ffn.h:280-298`）是 MoE 场景的关键：若某个专家的 `tokens <= baseM`（M 方向切不开，一个核就能吃完），就先把它缓存起来，攒够 `maxExpertParallelism` 个再让这些专家**并行**分占核；若 `tokens > baseM`，则这个专家独占全部核、单独计算。对本例（无专家，`tokens = 1024 > 128`）走后者，`expertParallelism = 1`。

Step2 的 `SyncAll<true>()` 是 Cube-Vector 协同的必要同步：MM1 的 20 个核各自只算出输出的一小块，而 MM2 的每个核需要读**整行**激活结果（它的 A 矩阵是 $208 \times 4096$，横向跨 4 个核的输出），所以必须等所有核都完成 MM1 + 激活后才能开始 MM2。设计文档 §1 第 4 条说的正是这件事。是否需要在 MM1 与 MM2 之间同步由 `CheckSyncBeforeMM1()` 预先判断（本例 `waitIterateAll = true`，因为 MM2 最少只用 4 个核而 MM1 要用 20 个）。

**步骤 2：MM1Compute——Cube 做第一个 MatMul**（`ffn_base.h:170-208`）：

```cpp
// ffn/ffn/op_kernel/ffn_base.h:173-198（节选）
uint32_t mIdx = baseBlockIdx / mnConfig.blockDimN;              // 本核在 M 方向的编号
uint32_t nIdx = baseBlockIdx % mnConfig.blockDimN;              // 本核在 N 方向的编号
uint32_t tailN = nIdx * mnConfig.singleN;
uint32_t curSingleN = (nIdx == mnConfig.blockDimN - 1) ? (mnConfig.n - tailN) : mnConfig.singleN;
uint32_t curSingleM =
    (mIdx == mnConfig.blockDimM - 1) ? (mnConfig.m - mIdx * mnConfig.singleM) : mnConfig.singleM;
uint64_t outOffset = uint64_t(outRowOffset + mIdx * mnConfig.singleM) * n1 + tailN;
uint64_t xCoreOffset = uint64_t(tokensOffset + mIdx * mnConfig.singleM) * k1;
uint64_t w1CoreOffset = expertIdx * (uint64_t)k1 * n1;
w1CoreOffset += tailN;                                          // ND 格式：按列偏移

mm1.SetOrgShape(mnConfig.m, n1, k1);
mm1.SetSingleShape(curSingleM, curSingleN, k1);
mm1.SetTensorA(xGm[xCoreOffset]);
mm1.SetTensorB(weight1Gm[w1CoreOffset]);
if (hasBias1) { mm1.SetBias(bias1Gm[expertIdx * n1 + tailN]); } else { mm1.ClearBias(); }
mm1.template IterateAll<true>(mm1WorkspaceGm[outOffset], false);   // 同步：算完才返回
mm1.End();
```

`baseBlockIdx = coreIdx % coreNumEachExpert` 就是 §3.3 那张 5×4 网格里的编号；`mIdx / nIdx` 把一维核号还原成二维坐标，`curSingleM / curSingleN` 处理最后一行/列的尾巴。`IterateAll<true>` 的模板参数 `sync = true` 表示阻塞到 MatMul 完成并把 L0C 写到 `mm1WorkspaceGm`，这样后面的 Vector 才能安全地读它。

**步骤 3：Elewise1——Vector 做激活**（`ffn_base.h:243-282` + `324-341`）。MM1 结果在 workspace1，激活结果写到 workspace2，用两层循环按 $64 \times 256$ 的 tile 搬运：

```cpp
// ffn/ffn/op_kernel/ffn_base.h:253-281（节选）
for (uint32_t offsetM = 0; offsetM < curSingleM; offsetM += ubBaseM) {       // ubBaseM = 64
    uint32_t curBaseM = ubBaseM;
    if (offsetM + ubBaseM >= curSingleM) { curBaseM = curSingleM - offsetM; }
    uint32_t curBaseN1 = ubBaseN;                                            // ubBaseN = 256
    for (uint32_t offsetN = 0; offsetN < curSingleN; offsetN += ubBaseN) {
        if (offsetN + ubBaseN >= curSingleN) { curBaseN1 = curSingleN - offsetN; }
        computeBaseN1 = AlignUp<GetNumInUbBlock<c1T>>(curBaseN1);
        computeSize = curBaseM * computeBaseN1;
        LocalTensor<c1T> inLocal = vecInQueue.AllocTensor<c1T>();
        intriParams1.blockLen = curBaseN1 * sizeof(c1T);       // 每行真实字节数
        intriParams1.blockCount = curBaseM;                    // 行数
        intriParams1.srcStride = (n1 - curBaseN1) * sizeof(c1T); // GM 里跳过其他核负责的列
        intriParams1.dstStride = 0;
        uint64_t offset = (uint64_t)(offsetM)*n1 + offsetN;
        DataCopyPad(inLocal, mm1WorkspaceGm[mm1OutOffset + offset], intriParams1, padParams);
        vecInQueue.EnQue(inLocal);
        Elewise1Compute(computeSize);
        LocalTensor<T> activeResUb = vecOutQueue.DeQue<T>();
        intriParams2.dstStride = (n1 - curBaseN1) * sizeof(T);  // 写回时同样跳过
        DataCopyPad(mm2WorkspaceGm[activeOffset + offset], activeResUb, intriParams2);
        vecOutQueue.FreeTensor(activeResUb);
    }
}
```

`srcStride / dstStride = (n1 - curBaseN1) * sizeof(T)` 是关键：workspace 里一行有 $N_1 = 4096$ 列，本核只负责其中 `singleN = 1024` 列，所以搬进 UB 时跳过其他核的列、搬回去时也跳过。激活本身只是一次分发：

```cpp
// ffn/ffn/op_kernel/ffn_base.h:329-340（节选）
ActiveType active = ActiveType(activeType);
if (active == ActiveType::FASTGELU) {
    FasterGelu(activeResUb, mm1ResUb, ubTemp, computeSize);
} else if (active == ActiveType::RELU) {
    Relu(activeResUb, mm1ResUb, computeSize);
} else if (active == ActiveType::SILU) {
    Silu(activeResUb, mm1ResUb, computeSize);
} else if (active == ActiveType::GELU) {
    Gelu(activeResUb, mm1ResUb, ubTemp, computeSize);
}
```

`Gelu` / `FasterGelu` 是 CANN 的高阶 API，需要一块 `ubTemp` 临时空间——§3.3 算出的 112 KB `ubRestBytes` 就是给它们的（`Init()` 里 `pipe->InitBuffer(tmpBuff, ubRestBytes)`，`ffn_base.h:116-120`）。高精度路径的 `Elewise1ComputeHighPrecision()` 多一步 `Cast(activeResUb, activeResUbFp32, RoundMode::CAST_ROUND, computeSize)`，并且因为输入是 FP32，每 tile 行数减半（`curBaseM = ubBaseM / 2`，`ffn_base.h:287`）。

**步骤 4：MM2Compute——Cube 做第二个 MatMul**（`ffn_base.h:394-436`）。结构 MM1Compute 与完全对称，只有三处不同：A 矩阵换成 `mm2WorkspaceGm[xCoreOffset]`（激活结果）、输出直接写 `yGm`、以及 `IterateAll<sync = false>` **异步**发射：

```cpp
// ffn/ffn/op_kernel/ffn_base.h:423-435（节选）
mm2.SetOrgShape(mnConfig.m, n2, k2);
mm2.SetSingleShape(curSingleM, curSingleN, k2);
mm2.SetTensorA(mm2WorkspaceGm[xCoreOffset]);
mm2.SetTensorB(weight2Gm[w2CoreOffset]);
if (hasBias2) { mm2.SetBias(bias2Gm[expertIdx * n2 + tailN]); } else { mm2.ClearBias(); }
mm2.template IterateAll<sync>(yGm[outOffset], 0, false, !sync && waitIterateAll);
if (sync || (!sync && !waitIterateAll)) {
    mm2.End();
}
```

MM2 之后没有 Vector 步骤，所以不需要等它算完；`mm2WaitStatus = waitIterateAll` 记录"还有一次 MM2 没等"，由下一轮的 `SyncBeforeMM1()` 或循环结束时的 `MM2Process()` 来 `WaitIterateAll()`。这样 MM2 的尾段可以和下一个专家的 MM1 前段重叠（§5）。

### 4.4 用 §1.3 的 shape 走一遍单个核的执行

以核 0（`mIdx = 0, nIdx = 0`，负责 MM1 输出的 $[0:208, 0:1024]$ 块）为例，按时间顺序列出它做的事：

| 阶段 | 动作 | 数据量 |
|---|---|---|
| Init | 绑定 GM 地址；`InitBuffer(vecInQueue, 1, 20480 × 2)`、`InitBuffer(vecOutQueue, 1, 20480 × 2)`、`InitBuffer(tmpBuff, 114656)` | UB 共 196576 B |
| 读 expert_tokens | 无专家，`ubTokens[0] = 1024` | — |
| KernelTiling | `m=1024, n=4096 → singleM=208, singleN=1024, blockDim 5×4` | — |
| MM1 | 读 x 的 208 行（`xCoreOffset = 0`）、W1 的 1024 列；K 方向 1024/64 = 16 次累加；结果写 workspace1 `[0:208, 0:1024]` | 读 416 KB + 2 MB，写 416 KB |
| SyncAll | 等所有 20 个核完成 MM1 + 激活 | — |
| 激活 | 16 个 tile（M 方向 64/64/64/16，N 方向 256×4），每个 tile：GM→UB 32 KB、`Gelu`、UB→GM 32 KB | 读 416 KB，写 416 KB |
| SyncAll（Step2） | 保证 workspace2 完整 | — |
| KernelTiling（MM2） | `m=1024, n=1024 → singleM=208, singleN=256` | — |
| MM2 | 读 workspace2 的 208 行 × 4096 列、W2 的 256 列；K 方向 4096/64 = 64 次累加；写 y `[0:208, 0:256]` | 读 1.6 MB + 2 MB，写 104 KB |

Cube 侧每核 MM1 做 $208 \times 1024 \times 1024 \approx 2.18 \times 10^8$ 次乘加，MM2 做 $208 \times 256 \times 4096 \approx 2.18 \times 10^8$ 次乘加——两者相等，再次印证 §1.2 的观察。Vector 侧每核处理 $208 \times 1024 \approx 2.1 \times 10^5$ 个元素，相对 Cube 的 $10^8$ 量级少了三个数量级，这正是设计文档 §4 说"激活函数时间占比小于 5%"的原因。

### 4.5 内存管理与 UB 容量验证

把 §3.3、§4.4 的数字按 `Init()`（`ffn_base.h:113-120`）的分配方式汇总：

| 存储单元 | 缓冲区 | 算式 | 占用 | 容量 | 验证 |
|---|---|---|---|---|---|
| UB | `vecInQueue`（MM1 结果，FP16） | `ubCalSize × sizeof(c1T)` = 20480 × 2 | 40 KB | 192 KB | |
| UB | `vecOutQueue`（激活结果，FP16） | `ubCalSize × sizeof(T)` = 20480 × 2 | 40 KB | | |
| UB | `ubTemp`（Gelu 临时空间） | `ubRestBytes` | 112 KB | | |
| UB | expert_tokens | 32 B 对齐 | 32 B | | 合计 196608 B = **192 KB ≤ 192 KB** ✓ |
| L0A | A 矩阵双缓冲 | 2 × (128 × 64 × 2) | 32 KB | 64 KB | ✓ |
| L0B | B 矩阵双缓冲 | 2 × (256 × 64 × 2) | 64 KB | 64 KB | ✓（恰好占满） |
| L0C | C 矩阵，单缓冲 | 128 × 256 × 4 | 128 KB | 128 KB | ✓（恰好占满，故 `dbL0C = 1`） |
| L1 | A 区 + B 区 | 8 × 16 KB + 8 × 32 KB | 384 KB | 512 KB | ✓ |

这张表解释了为什么 baseM/baseN/baseK 是 128/256/64 而不能更大：L0B 和 L0C 已经**恰好占满**，任何一个量翻倍都会溢出。设计文档 §3.2 的 UB 分配表也给了同样的结论：高性能 FP16 场景 8 份（IO 4 份 + API 临时 4 份），`64 × 256 × 2 B = 32 KB` 一块，总计 128 KB；本例因为 `ubRestBytes` 吸收了全部剩余空间，实际 IO 块取 20 KB、临时块取 112 KB。

## 5. 性能设计

**Cube 侧：用满 L0、减少搬运。** 设计文档 §3.1 给出的目标是"计算/搬运比" $baseM \cdot baseN \cdot baseK / (baseM \cdot baseK + baseN \cdot baseK) = 1 / (1/baseM + 1/baseN)$，它随 baseM、baseN 增大而增大；而 L0C 的 $baseM \cdot baseN \cdot 4 < 128\,\mathrm{KB}$ 又限制了两者乘积。128/256 就是在这条约束下让比值最大的 16 对齐解。L1 的 `depthA1 = depthB1 = 8` 双缓冲让 MTE2 搬下一块 A/B 时 Cube 可以继续算当前块。

**多核：M/N 两轴切分的取舍。** `KernelTiling()` 的 while 循环（§3.3 的表）在"少切 N 多切 M"和"少切 M 多切 N"之间选单核块面积最小的方案。设计文档 §3.1 还说明了为什么不在 K 轴分核：K 轴切分需要额外累加或 atomic add，早期尝试性能不达预期，因此当前实现只在 M/N 和专家维上分核。

**MoE：专家并行。** 当每个专家的 token 数都很少（$m_e \le baseM$）时，单个专家的 MatMul 填不满 20 个核，`ComputeExpertParallelNum()` 会把最多 `MAX_EXPERT_PARALLELISM = 10` 个专家缓存在一起（`ffn.h:76`），让它们各分一部分核同时计算。设计文档 §3.1 的例子：8 个专家各 16 个 token，MM1 的 $N_1 = 2560$ 只够切 10 份，于是让两个专家各占 10 个核并行。混合并行的策略是"m 相近的专家放一起"，避免 `SyncAll` 时一半核空等。

**流水：MM2 与下一轮 MM1 重叠。** MM2 用 `IterateAll<false>` 异步发射（§4.3 步骤 4），下一个专家的 MM1 可以在 `SyncBeforeMM1()` 里先 `WaitIterateAll()` 再 `SyncAll()`，把等待推迟到必须同步的那一刻。无专家时只有一轮，这个优化体现不出来；但在 MoE 的 8～256 个专家循环里，它是 Cube 利用率的重要来源。

**伪量化场景的 CV 流水。** 设计文档 §4.2 描述了伪量化路径（key 6/12）如何让 Vector 上的 `CastWeight`（把 INT8/INT4 权重反量化成 FP16）与 Cube 上的 MatMul 并行：`CastWeight2` 与 MM1 同时跑，`CastWeight1` 与上一轮 MM2 同时跑。非量化场景没有做这类专门优化，因为激活函数的占比不到 5%。

## 6. 调用与测试

### 6.1 aclnn 两段式接口

FFN 有三个版本的接口（`aclnnFFN` / `aclnnFFNV2` / `aclnnFFNV3`），示例用的是 V3（`op_host/op_api/aclnn_ffn_v3.h:79-85`）：

```cpp
aclnnStatus aclnnFFNV3GetWorkspaceSize(
    const aclTensor *x, const aclTensor *weight1, const aclTensor *weight2, const aclTensor *expertTokensOptional,
    const aclTensor *bias1Optional, const aclTensor *bias2Optional, const aclTensor *scaleOptional,
    const aclTensor *offsetOptional, const aclTensor *deqScale1Optional, const aclTensor *deqScale2Optional,
    const aclTensor *antiquantScale1Optional, const aclTensor *antiquantScale2Optional,
    const aclTensor *antiquantOffset1Optional, const aclTensor *antiquantOffset2Optional, const char *activation,
    int64_t innerPrecise, bool tokensIndexFlag, const aclTensor *y, uint64_t *workspaceSize, aclOpExecutor **executor);
aclnnStatus aclnnFFNV3(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

14 个张量 + `activation` + `inner_precise` + `tokens_index_flag` 三个属性。`examples/test_aclnn_ffn.cpp` 的核心调用（一个 4×2 的小例子）：

```cpp
// ffn/ffn/examples/test_aclnn_ffn.cpp:81-84, 118-127（节选）
std::vector<int64_t> selfShape = {4, 2};
std::vector<int64_t> weight1Shape = {2, 2};     // K1=2, N1=2
std::vector<int64_t> weight2Shape = {2, 2};     // K2=2, N2=2
// ... 创建 aclTensor（ACL_FLOAT16）
ret = aclnnFFNV3GetWorkspaceSize(self, weight1, weight2, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, "relu", 1, false, out, &workspaceSize, &executor);
ret = aclnnFFNV3(workspaceAddr, workspaceSize, executor, stream);
```

把 shape 换成 §1.3 的例子，只需 `selfShape = {1024, 1024}`、`weight1Shape = {1024, 4096}`、`weight2Shape = {4096, 1024}`，`activation` 传 `"gelu"`，其余可选参数全传 `NULL`，返回的 `workspaceSize` 应为 §3.4 算出的 33,555,712 字节。

### 6.2 UT 的组织方式

和 RoPE 一样分三层，但多了一个 `tests/comm/` 目录放共用代码：

| 文件 | 测什么 |
|---|---|
| `tests/utest/ts_ffn_tiling.cpp` | 16 个 `FFNCase`，每个声明张量、`expertTokens` 取值、激活函数、`inner_precise`，断言 `ExpectTilingKey` 与 `blockDim`；在 `Ts_FFN_WithParam_Ascend910B3` 和 `Ascend310P3` 两个套件上实例化 |
| `tests/utest/ts_ffn_kernel.cpp` | 同样的 `FFNCase` 结构，在真实 910B3 上跑 kernel 并与 golden 比对（用例名与 tiling UT 一一对应，便于对照 tiling key 与实际执行结果） |
| `tests/utest_aclnn/ts_aclnn_ffn.cpp` | aclnn 接口层 |
| `tests/comm/src/ffn_case.cpp`、`ffn_param.cpp`、`aclnn_ffn_case.cpp` | 三层共用的用例执行、参数构造、golden 生成 |

`ts_ffn_tiling.cpp:42-56` 的 `FFN_Moe_Case0` 是一个很好的对照：$x = [1024, 5120]$、16 个专家各 64 个 token、`W_1 = [16, 5120, 20480]$、`inner_precise = 1`，期望 tiling key 为 **2000**——与我们 §3.2 对"两个 MatMul 同 baseM/N/K 时加 2000"的分析一致；`Case8` 把 `inner_precise` 改成 0，期望 key 变为 **3**。这两个用例可以作为验证本文 §3.2 的现成实验。

## 7. 面试与工作中怎么讲这个算子

**Q1：FFN 算子为什么需要 workspace？能不能不要？**

不能。两个 MatMul 之间夹着一个 Vector 侧的激活，而 Cube 的输出在 L0C、Vector 的输出在 UB，两者互不可见，只能在 GM 交接。所以 workspace1 放 MM1 结果、workspace2 放激活结果（§3.4）。本例各 8 MB，走高精度路径时 workspace1 翻倍到 16 MB。此外还有 1280 字节的同步 flag 和 16 MB 系统预留。

**Q2：Cube 的 baseM/baseN/baseK 是怎么定出来的？**

三个 L0 容量约束联立：L0B 双缓冲 $2 \cdot baseN \cdot baseK \cdot 2\,\mathrm{B} \le 64\,\mathrm{KB}$、L0A 双缓冲 $2 \cdot baseM \cdot baseK \cdot 2\,\mathrm{B} \le 64\,\mathrm{KB}$、L0C 单缓冲 $baseM \cdot baseN \cdot 4\,\mathrm{B} \le 128\,\mathrm{KB}$。代码先固定 `baseN = BEST_BASEN = 256`，由 L0B 反推 baseK = 64，再由 L0A 和 L0C 取小得到 baseM = 128（§3.3）。这套推导和设计文档 §3.1 的"128/64/256 最优组合"完全对应。

**Q3：Host 侧 tiling 算了 singleCoreM/N，为什么 kernel 里还要再算一次 `KernelTiling()`？**

因为 MoE 场景下每个专家的 token 数只在 Device 上（`expert_tokens` 是 aclTensor），Host 只能按 `maxTokens = bs` 做最坏情况规划，并据此分配 workspace；真正的 M/N 分核要到 kernel 读出 `tokens` 后才能算（§1.2、§4.3）。同时 `KernelTiling()` 还要在运行时决定是否让多个小专家并行分核。

**Q4：MatMul 和激活之间的 `SyncAll` 为什么不能省？**

MM1 按 M、N 两轴切到 20 个核，每个核只产出 $208 \times 1024$ 的一块；而 MM2 的每个核要读激活结果的**整行**（$208 \times 4096$，横跨 4 个核的 MM1 输出）。不等所有核写完 workspace2 就开始 MM2，会读到未激活的数据。代码在 Step2 用 `SetFlag/WaitFlag<HardEvent::MTE3_S>` 保证 MTE3 写回完成，再 `SyncAll<true>()`（§4.3）。

**Q5：tiling key 2000 的"单 MatMul"是什么意思？为什么本例会命中？**

当 MM1 和 MM2 的 baseM/baseN/baseK 完全相同时，两者的 L1/L0 布局也一样，Host 给 key 加 2000，kernel 只构造一个 `Matmul` 对象、注册一份 tiling，MM1 和 MM2 共用它（§4.1）。本例 $K_1 = N_2$、$N_1 = K_2$ 使两个 MatMul 的形状互为转置，Cube 侧推导出的 128/256/64 自然相同。

## 8. 参考资料

- 仓库与文档：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md) · [算子开发指南](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/develop/aicore_develop_guide.md)
- FFN 算子：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/ffn/ffn/README.md) · [FFN 融合算子设计介绍](https://gitcode.com/cann/ops-transformer/blob/9.0.0/ffn/ffn/docs/FFN算子设计介绍.md) · [aclnnFFNV3 接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/ffn/ffn/docs/aclnnFFNV3.md)
- 源码：[ffn_tiling.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/ffn/ffn/op_host/ffn_tiling.cpp) · [ffn.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/ffn/ffn/op_kernel/ffn.cpp) · [ffn_base.h](https://gitcode.com/cann/ops-transformer/blob/9.0.0/ffn/ffn/op_kernel/ffn_base.h) · [ffn.h](https://gitcode.com/cann/ops-transformer/blob/9.0.0/ffn/ffn/op_kernel/ffn.h)
- 论文：[Attention Is All You Need](https://arxiv.org/abs/1706.03762)（FFN 的原始定义，公式 2）· [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)（GEGLU / SwiGLU 的来源）
- Ascend C 文档：[《Ascend C 算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)（重点看"MatMul 高阶 API"和"Cube/Vector 协同"相关章节）
- 本系列上一篇：[01 RoPE——纯 Vector 算子的工程结构](./01-rotary-position-embedding.md)

<!-- 事实核对记录
以下断言均已在 /home/z00802863/ops-transformer（分支 9.0.0，commit a138580d）中用 grep 回查：
1. tiling key 常量：grep "ONE_MATMUL = 2 \* 1000\|HIGH_PERFORMANCE_KEY = 0\|HIGH_PRECISION_KEY = 3" ffn/ffn/op_host/ffn_tiling.cpp → 第 49-52 行命中；"ONE_MATMUL" 在 FFNSetTilingKey 第 1924 行用于 featureKey += ONE_MATMUL。
2. Cube tiling 常量：grep "BEST_BASEN = 256\|MAX_BASEM = 256\|BEST_L1_PART1 = 160 \* 1024\|BEST_L1_PART2 = 128 \* 1024" ffn/ffn/op_host/ffn_tiling.cpp → 第 113-116 行命中；baseK 公式 "(platInfo.l0BSize / CONSTANT_TWO) / (baseN * xDataTypeSize)" 在第 1059、1142 行命中。
3. UB 分份常量：grep "UB_PEFORMENCE_BLOCK_NUM_FP16 = 8\|UB_PEFORMENCE_IO_USED_BLOCK_FP16 = 4\|UB_PRECISION_BLOCK_NUM_FP16 = 18\|UB_PER_BLOCK_ALIGN = 4 \* 1024" ffn/ffn/op_host/ffn_tiling.cpp → 第 125、131、133-134 行命中。
4. kernel 任务类型与 key 2000 分发：grep "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)\|KERNEL_TASK_TYPE(2000, KERNEL_TYPE_MIX_AIC_1_1)\|TILING_KEY_IS(2000)" ffn/ffn/op_kernel/ffn.cpp → 第 108、111-112 行命中。
5. shape 约束 K1=N2 与 M 轴 INT32 检查：grep "K1=N2, K1<65536" ffn/ffn/README.md → 第 162 行；grep "32Byte-aligned M dim cannot be greater than INT32_MAX" ffn/ffn/op_host/ffn_tiling.cpp → 第 418 行。
6. 设备侧分核函数：grep "__aicore__ inline void KernelTiling" ffn/ffn/op_kernel/ffn.h → 第 303 行；"ComputeExpertParallelNum" 定义在第 280 行、调用在 ffn_base.h 第 629-630 行。
7. Cube→Vector→Cube 的交接 API：grep "IterateAll<true>(mm1WorkspaceGm" ffn/ffn/op_kernel/ffn_base.h → 第 197 行；"IterateAll<sync>(yGm" → 第 432 行；"SyncAll<true>()" → 第 638 行。
8. workspace 公式：grep "SYS_WORKSPACE_SIZE = 16 \* 1024 \* 1024" ffn/ffn/op_host/ffn_tiling.cpp → 第 96 行；"workspaces\[0\] = workspace1Size + workspace2Size + syncWorkspaceSize + SYS_WORKSPACE_SIZE" → 第 1970 行。
9. UT 对 key 2000/3 的断言：grep -n "ExpectInfo(true, 2000\|ExpectInfo(true, 3," ffn/ffn/tests/utest/ts_ffn_tiling.cpp → 第 46、116、161、175 行命中。
-->
