---
title: ops-transformer 算子精读（09）：MoE 量化与 SwiGLU——INT8 下 GroupedMatMul 的融合实现
date: 2026-12-14 14:30:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, MoE, 量化, INT8, SwiGLU]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）阅读源码整理。所有代码片段均直接摘自仓库，文中路径相对于仓库根目录。本篇精读 `gmm/grouped_matmul_swiglu_quant`（下称 GMM-SwiGLU-Quant），并用一节概述它在 MoE 流水线里的上游 `moe/moe_init_routing_quant_v2`。

## 0. 为什么讲这个算子（岗位视角）

系列前几篇把 MoE 的"路由 → 重排 → 分组矩阵乘 → 合并"走了一遍，但都停留在浮点：第 05 篇的 GroupedMatMul 吃的是 fp16/bf16 的 x 和 weight。真实部署里，专家层几乎一定是量化的——权重是 INT8 甚至 INT4，激活在进专家前被量化成 INT8，专家算完又要再量化一次交给下一层。**`grouped_matmul_swiglu_quant` 就是把"INT8 分组矩阵乘 → 反量化 → SwiGLU → 再量化"这四步融成一个 kernel 的算子**，是岗位 JD 里"量化 / INT8 / 量化感知"这组关键词在仓库里最直接的落点。

| 岗位 JD 关键词（归纳） | 真正要掌握的技术点 | 本算子里的对应 | 本文章节 |
|---|---|---|---|
| 熟悉 INT8 量化：对称 / 非对称、per-token / per-channel | scale 的 shape 与广播方向、zero-point 的有无、round 的位置 | 输入侧 per-token `x_scale[M]` × per-channel `weight_scale[E,N]` 反量化；输出侧 per-token 对称量化 `y_scale[M]` | §1.2、§4.3 |
| 量化与计算的融合 | 反量化放在 MatMul 之后、量化放在激活之后，中间量不落 GM | Cube 出 int32 → Vector 乘 scale → SwiGLU → ReduceMax → INT8 | §4.2、§4.3 |
| Cube / Vector 协同 | 两种核如何分工、通过什么介质交接、用什么同步 | `KERNEL_TYPE_MIX_AIC_1_2`，Cube 写 int32 到 workspace，`SyncAll` 后 Vector 读 | §4.2、§5 |
| Grouped GEMM 与 group_list / offset 语义 | cumsum 分组、各组 M 不等时的多核分配 | `group_list` 前缀和；跨组平铺调度 | §1.2、§4.3 |
| 大 shape 下的 workspace 分块 | M 超过 workspace 容量时如何分轮流水 | tiling key 1：双 workspace 交替 | §3.4、§5 |
| INT4 权重（W4） | INT4 如何在 Cube 上算、辅助矩阵的作用 | tiling key 2：A8W4 MSD 三段式 | §3.2、§5 |
| 量化感知训练（QAT） | QAT / PTQ 产出的 scale 在推理图里怎么被消费 | 本算子不做训练，只消费离线量化得到的 `weight_scale` | §7 |

先把几个容易混的概念按本算子文档和代码能确认的范围说清楚（详见 §1.2）：

- **对称 vs 非对称**：对称量化只用一个 scale，$q = \mathrm{round}(x / s)$；非对称量化多一个 offset（zero-point）。本算子的**输出**量化是对称的；README 给出了非对称公式但标注"暂不支持"，aclnn 接口里的 `outputOffset` 是预留参数、必须传空指针。
- **per-token vs per-channel**：指 scale 沿哪个方向共享。`x_scale` 形状 `[M]`，一个 token 一个值，沿 N 方向广播——per-token；`weight_scale` 形状 `[E, N]`，一个专家的每个输出通道一个值，沿 M 方向广播——per-channel。
- **FP8**：本算子不涉及，仓库内也没有 FP8 路径；JD 里的 FP8 关键词不在本篇范围。

## 1. 算子是什么

### 1.1 基本信息

| 项目 | 内容 | 来源 |
|---|---|---|
| 算子名 | `GroupedMatmulSwigluQuant`，目录 `gmm/grouped_matmul_swiglu_quant` | `op_host/grouped_matmul_swiglu_quant_def.cpp` |
| 芯片 | `ascend910b`、`ascend910_93`（A2 / A3），`kirinx90`、`kirin9030`；接口文档标注 Ascend 950 不支持 | def.cpp:65-70；`docs/aclnnGroupedMatmulSwigluQuant.md` |
| 输入 | `x` INT8 `[M,K]`；`weight` INT8（5 维 FRACTAL_NZ）或 INT4（ND / NZ）；`weight_scale` FLOAT / BF16 / FLOAT16（A8W8）或 UINT64（A8W4）；`x_scale` FLOAT `[M]`；`weight_assistance_matrix` FLOAT（可选，仅 A8W4）；`group_list` INT64 `[E]` | def.cpp:22-46 |
| 输出 | `y` INT8 `[M, N/2]`；`y_scale` FLOAT `[M]` | `op_host/grouped_matmul_swiglu_quant_infershape.cpp:26-48` |
| 属性 | `is_enable_weight_assistance_matrix`（Bool，默认 true）、`dequant_mode`（Int，默认 0） | def.cpp:55-56 |
| 约束 | N ≤ 10240；A8W8 场景 K < 65536、weight 必须是 FRACTAL_NZ；A8W4 场景 K < 20000 | README「约束说明」、接口文档「约束说明」 |

一个值得注意的文档差异：README 的参数表里还列着 `bias`（INT32）和 `offset`（FLOAT32）两个输入，并注明"当前版本不支持"；而 `def.cpp` 实际登记的输入只有上表 6 个。再看 aclnn 接口文档，`bias` 参数的描述已变成"计算矩阵乘时的辅助矩阵，对应公式中的 weightAssistMatrix，仅 A8W4 场景生效，A8W8 场景需传空指针"——也就是说接口参数名保留了历史，语义已经换成 A8W4 的辅助矩阵。读这个算子时以 `def.cpp` 和接口文档为准。

### 1.2 数学定义

**分组**。`group_list` 是前缀和（cumsum）：`group_list[i]` 表示前 `i+1` 个专家累计处理的 token 数。第 `i` 个专家处理 `x[group_list[i-1] : group_list[i]]`，行数 $M_i = groupList[i] - groupList[i-1]$。README 用 `groupList=[3,4,4,6]` 举例：专家 0 处理 3 行，专家 1 处理 1 行，专家 2 处理 0 行（空组要跳过），专家 3 处理 2 行。`group_list[-1]` 之后的输出行不会被写入。

**四步计算**（A8W8 场景，摘自接口文档）：

$$C_{i} = (X_{i} \cdot W_{i}) \odot x\_scale_{i\,\text{Broadcast}} \odot w\_scale_{i\,\text{Broadcast}}$$

$$C_{i,act},\; gate_{i} = \mathrm{split}(C_{i}) \qquad S_{i} = \mathrm{Swish}(C_{i,act}) \odot gate_{i}, \quad \mathrm{Swish}(x) = \frac{x}{1+e^{-x}}$$

$$Q\_scale_{i} = \frac{\max(|S_{i}|)}{127} \qquad Q_{i} = \left\lfloor \frac{S_{i}}{Q\_scale_{i}} \right\rceil$$

把每个量的 shape 和 dtype 对上：

<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:8px 0;">
  <span style="background:#e3f2fd;padding:4px 10px;border-radius:4px;">X_i: INT8 [M_i, K]</span>
  <span style="background:#e8f5e9;padding:4px 10px;border-radius:4px;">W_i: INT8 [K, N]</span>
  <span style="background:#fff3e0;padding:4px 10px;border-radius:4px;">X_i·W_i: INT32 [M_i, N]</span>
  <span style="background:#fce4ec;padding:4px 10px;border-radius:4px;">x_scale_i: FP32 [M_i, 1] → 沿 N 广播</span>
  <span style="background:#f3e5f5;padding:4px 10px;border-radius:4px;">w_scale_i: FP32 [1, N] → 沿 M 广播</span>
</div>

<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:8px 0;">
  <span style="background:#e0f2f1;padding:4px 10px;border-radius:4px;">C_i: FP32 [M_i, N]</span>
  <span style="background:#e0f2f1;padding:4px 10px;border-radius:4px;">act = C_i[:, 0:N/2]</span>
  <span style="background:#e0f2f1;padding:4px 10px;border-radius:4px;">gate = C_i[:, N/2:N]</span>
  <span style="background:#fff8e1;padding:4px 10px;border-radius:4px;">S_i: FP32 [M_i, N/2]</span>
  <span style="background:#ffebee;padding:4px 10px;border-radius:4px;">y_scale: FP32 [M_i, 1] per-token</span>
  <span style="background:#ffebee;padding:4px 10px;border-radius:4px;">y: INT8 [M_i, N/2]</span>
</div>

三件事值得点出来：

1. **MatMul 的输出是 INT32**。INT8 × INT8 在 K 上累加，结果天然是 32 位；反量化（乘 scale）被推迟到 Vector 上做，Cube 全程只做整数乘加。
2. **N 是 gate 与 up 拼接后的宽度**。权重 `W_i` 的列被 `split` 成两半：前半 `C_act` 过 Swish，后半 `gate` 线性相乘，所以输出宽度是 N/2。注意 README 把过 Swish 的那半叫 `act`、线性相乘的那半叫 `gate`，与 LLaMA 代码里 `gate_proj`（过 silu）/ `up_proj`（线性）的习惯正好相反——以公式为准，不要被名字带偏。
3. **输出量化是 per-token 对称量化**：每一行取绝对值最大值除以 127 作为 scale，没有 offset。

**非对称量化（文档列出、暂不支持）**。README 给出的公式是 $Q\_scale = (\max(S) - \min(S)) / 255$，$Q\_offset = -128 - \lfloor \min(S) / Q\_scale \rceil$，$Q = \lfloor S / Q\_scale + Q\_offset \rceil$。它把浮点区间 $[\min, \max]$ 映射到 INT8 的 $[-128, 127]$，比对称量化的 $[-127, 127]$ 多用一个刻度，代价是多一次 ReduceMin 和一个 offset 输出。本版本代码里没有这条路径。

| 量化方式 | scale 形状 | 广播方向 | zero-point | 本算子 |
|---|---|---|---|---|
| per-token 对称（输出） | `[M]` | 沿 N | 无 | 已实现（§4.3.5） |
| per-channel 对称（权重反量化） | `[E, N]` | 沿 M | 无 | 已实现（§4.3.3） |
| per-token 非对称（输出） | `[M]` + offset `[M]` | 沿 N | 有 | 文档列出，暂不支持 |
| per-channel 非对称反量化（输入） | `[E, N]` offset | 沿 M | 有 | 接口预留 `offset`，需传空指针 |

### 1.3 贯穿全文的 shape 例子

取 MoE 主线一贯的配置：8 个专家、top-k 展开后共 1024 个 token、隐藏维 K = 4096。专家层的中间维取 4096，gate 与 up 拼接后 N = 2 × 4096 = 8192，SwiGLU 之后输出回到 4096。这里要说明一下为什么不是 LLaMA-7B 那种 2 × 14336：接口文档约束 **N ≤ 10240**，28672 根本进不了这个算子；N = 8192 既满足约束，又让输出维度和输入隐藏维相等，前后文好对照。每组 token 数取 96 到 160 不等，加起来正好 1024。

<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:8px 0;">
  <span style="background:#e3f2fd;padding:4px 10px;border-radius:4px;">E = 8 个专家</span>
  <span style="background:#e8f5e9;padding:4px 10px;border-radius:4px;">M = 1024（每组 96 / 112 / 120 / 128 / 128 / 136 / 144 / 160）</span>
  <span style="background:#fff3e0;padding:4px 10px;border-radius:4px;">K = 4096</span>
  <span style="background:#f3e5f5;padding:4px 10px;border-radius:4px;">N = 8192 = 2 × 4096</span>
  <span style="background:#ffebee;padding:4px 10px;border-radius:4px;">输出 N/2 = 4096</span>
</div>

对应的 `group_list` 是 `[96, 208, 328, 456, 584, 720, 864, 1024]`。各张量的大小：

| 张量 | shape | dtype | 字节数 |
|---|---|---|---|
| `x` | `[1024, 4096]` | INT8 | 4 MB |
| `weight`（ND 视角） | `[8, 4096, 8192]` | INT8 | 256 MB（每个专家 32 MB） |
| `weight`（实际 5 维 NZ） | `[8, 256, 256, 16, 32]` = `[E, N/32, K/16, 16, 32]` | INT8 | 256 MB（只是重排） |
| `weight_scale` | `[8, 8192]` | FLOAT | 256 KB |
| `x_scale` | `[1024]` | FLOAT | 4 KB |
| MatMul 中间量 `X·W` | `[1024, 8192]` | INT32 | 32 MB（在 workspace 里） |
| `y` | `[1024, 4096]` | INT8 | 4 MB |
| `y_scale` | `[1024]` | FLOAT | 4 KB |

Cube 侧的计算量：$1024 \times 4096 \times 8192 = 34.4$ G 次乘加，合计 68.7 GFLOP；而 weights 要从 GM 读 256 MB——这正是为什么权重要提前量化成 INT8：换成 BF16 就是 512 MB，INT8 直接把专家层的访存量减半。核数按仓库 UT 里的假设取 20 个 Cube 核（`tests/ut/op_host/test_grouped_matmul_swiglu_quant_tiling.cpp:38-39` 的 `aicNum_ = 20`、`ubSize_ = 192 * 1024`），对应 40 个 Vector 核；真实芯片上这两个数由 `GetCoreNumAic()` / `GetCoreMemSize(UB)` 在 `TilingPrepare` 阶段读出。

### 1.4 上游衔接：`moe_init_routing_quant_v2` 在路由阶段就做量化

GMM-SwiGLU-Quant 的 `x` 是 INT8，`x_scale` 是 per-token 的浮点 scale——这两样东西是上游 `moe/moe_init_routing_quant_v2` 产出的。它承接 `moe_gating_top_k_softmax_v2` 的 `expertIdx`，做排序、扩展、分组统计，并且**在扩展的同时完成动态量化**（README「计算公式」第 5 步）：

$$dynamicQuantScale = \mathrm{row\_max}(|x|) / 127 \qquad quantResult = \mathrm{round}(x / dynamicQuantScale)$$

也就是对每个原始 token 的隐藏向量做 per-token 对称量化——和本算子输出量化的公式一模一样，只是作用在专家层之前。它有三个输出直接对应本算子的三个输入：

| `moe_init_routing_quant_v2` 的输出 | dtype / shape | 对应本算子的输入 | 说明 |
|---|---|---|---|
| `expandedXOut` | INT8，`[M, K]` | `x` | 按 `expertIdx` 扩展并量化后的 token；一个 token 被 k 个专家选中就复制 k 行 |
| `dynamicQuantScaleOutOptional` | FLOAT，`[M]`（接口文档：expandedXOut 去掉最后一维的形状） | `x_scale` | 每个扩展后 token 一个 scale |
| `expertTokensCountOrCumsumOutOptional` | INT32，`[E]`（`expertTokensCountOrCumsumFlag=1` 时为 cumsum） | `group_list` | 每个专家的累计 token 数 |

所以整条 INT8 MoE 专家层的数据流是：**路由阶段量化激活（`moe_init_routing_quant_v2`）→ 专家层 INT8 矩阵乘 + 反量化 + SwiGLU + 再量化（本算子）→ 下一层继续以 INT8 + scale 的形式传递**。浮点只在 Vector 核的 UB 里短暂出现。一个衔接细节：cumsum 输出是 INT32，而本算子的 `group_list` 要求 INT64，中间需要一次类型转换，由上层图完成（具体在哪一层转换，本文未在仓库内找到，待确认）。

## 2. 工程结构

### 2.1 目录结构

```text
gmm/grouped_matmul_swiglu_quant/
├── op_host/
│   ├── grouped_matmul_swiglu_quant_def.cpp         # 算子定义：6 个输入、2 个输出、2 个属性、4 个 SoC
│   ├── grouped_matmul_swiglu_quant_infershape.cpp  # 输出 y=[M, N/2]、y_scale=[M]，dtype INT8/FLOAT
│   ├── grouped_matmul_swiglu_quant_tiling.h/.cpp   # TilingData 结构体、三个 tiling key、UB 行数与 workspace 推导
│   └── op_api/aclnn_grouped_matmul_swiglu_quant.*  # aclnn 两段式接口（含 weight_nz 变体）
├── op_kernel/
│   ├── grouped_matmul_swiglu_quant.cpp             # kernel 入口：按 tiling key 分发到三条实现
│   ├── grouped_matmul_swiglu_quant.h               # key 0：Cube 一次算完 → Vector 一次处理（本文主路径）
│   ├── grouped_matmul_swiglu_quant_split_ws.h      # key 1：M 分轮，双 workspace 交替的流水实现
│   ├── grouped_matmul_swiglu_pipeline.h + *_a8w4_msd_pre/mid/post.h   # key 2：A8W4 的调度骨架与预处理 / 矩阵乘 / 后处理三段
│   └── grouped_matmul_swiglu_quant_utils.h         # 常量、MNConfig/VecConfig、ReduceMax、fp32→int8 转换
├── docs/aclnnGroupedMatmulSwigluQuant.md           # 接口文档（比 README 更新）；examples/ 下有 aclnn 调用示例
└── tests/ut/{op_host, op_kernel}/                  # tiling / infershape / aclnn / kernel 四层 UT
```

### 2.2 调用链路

```mermaid
flowchart TD
    A["用户代码: aclnnGroupedMatmulSwigluQuantGetWorkspaceSize 两段式接口第一段"] --> B["op_api: 入参校验, 调框架 GetWorkspaceSize"]
    B --> C["op_host Infershape: y = [M, N/2] INT8, y_scale = [M] FLOAT"]
    C --> D["op_host TilingGMMSwigluQuant: 读 x/weight dtype 判定 A8W8 或 A8W4"]
    D --> E["CalMaxRowInUb: 算 Vector 一次能装几行"]
    E --> F["mLimit 与 workspace: 16MB 系统预留 + M×N×4 中间量"]
    F --> G["SetTilingKey: 0 普通 / 1 分轮 workspace / 2 A8W4"]
    G --> H["SetBlockDim(aicNum): 启动 Cube 核数, 每个 Cube 配 2 个 Vector 核"]
    H --> I["kernel grouped_matmul_swiglu_quant: TILING_KEY_IS 分发"]
    I --> J["CubeProcess: 分组矩阵乘, int32 写 workspace"]
    J --> K["SyncAll 栅栏"]
    K --> L["VecProcess: 反量化, SwiGLU, ReduceMax, 量化写回"]
```

### 2.3 Host 与 Device 的契约：TilingData + TilingKey

`GMMSwigluQuantTilingData` 由三段组成（`op_host/grouped_matmul_swiglu_quant_tiling.h:24-52`）：

| 结构体 | 字段 | 含义 |
|---|---|---|
| `GMMSwigluBaseParams` | `groupNum`、`coreNum`、`K`、`N`、`M` | 规模与核数；`coreNum` 是 Cube 核数，Vector 核数在 device 上按 `× 2` 算出 |
| | `baseM`=128、`baseN`=256 | 固定写死的 Cube 分块 |
| | `mLimit`、`workSpaceOffset1/2` | workspace 一轮最多装多少行、A8W4 两段 workspace 的偏移 |
| | `quantGroupNum` | `weight_scale` 是 2 维（per-channel，记 1）还是 3 维（per-group，记 K 方向分组数） |
| `GMMSwiglu` | `maxProcessRowNum`、`groupListLen`、`tokenLen` | Vector 一次处理的行数、专家数、每行宽度 N（`tokenLen` 这个名字指的是 N，不是 token 数） |
| `TCubeTiling` | `mmTilingData` | 由 `MatmulApiTiling` 生成的 MatMul 内部 tiling（baseM/N/K、stepKa/Kb、depthA1/B1 等） |

Tiling key 只有三个值，编码方式比第 01 篇的 RoPE 简单得多——因为它不按 dtype / 布局细分，只区分**执行策略**：

| key | 触发条件（host 侧判定） | 实现类 | 一句话 |
|---|---|---|---|
| 0 | A8W8 且 `M ≤ 2 × mLimit` | `GMMSwigluCompute` | Cube 一口气把所有组算完，Vector 再一口气处理完 |
| 1 | A8W8 且 `M > 2 × mLimit` | `GMMSwigluSplitWorkSpaceCompute` | M 按 mLimit 分轮，两块 workspace 交替，Cube 与 Vector 流水 |
| 2 | `x` INT8 且 `weight` INT4 | `GMMSwigluQuantPipelineSchedule` | A8W4：先把 INT8 左矩阵拆成高低 4 位，再用 INT4 Cube 算 |

三个 key 都设置 `SetScheduleMode(BATCH_MODE_SCHEDULE)`（值为 1），`SetBlockDim(aicNum_)`。device 侧用 `GET_TILING_DATA_MEMBER` 分别取出三个子结构体。

## 3. Host 侧：Tiling 设计

### 3.1 算子定义（def.cpp 节选）

```cpp
// gmm/grouped_matmul_swiglu_quant/op_host/grouped_matmul_swiglu_quant_def.cpp:22-56（有删节）
this->Input("x").ParamType(REQUIRED)
    .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
this->Input("weight").ParamType(REQUIRED)
    .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT4, ge::DT_INT4})
    .Format({ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
             ge::FORMAT_FRACTAL_NZ});
this->Input("weight_scale").ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_UINT64, ge::DT_UINT64})
    // ...
this->Input("x_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT, /* ... */});
this->Input("weight_assistance_matrix").ParamType(OPTIONAL).DataType({ge::DT_FLOAT, /* ... */});
this->Input("group_list").ParamType(REQUIRED).DataType({ge::DT_INT64, /* ... */});
this->Output("y").ParamType(REQUIRED).DataType({ge::DT_INT8, /* ... */});
this->Output("y_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT, /* ... */});
this->Attr("is_enable_weight_assistance_matrix").AttrType(OPTIONAL).Bool(true);
this->Attr("dequant_mode").AttrType(OPTIONAL).Int(0);
```

dtype 列表里每一列是一种合法组合：前三列是 A8W8 的 `weight_scale` 取 FLOAT / BF16 / FLOAT16，后两列是 A8W4 的 `weight_scale` 为 UINT64、`weight` 分别为 ND 与 NZ 的 INT4。这就是接口文档里"A8W8 场景 weightScale 支持 FLOAT、FLOAT16、BFLOAT16；A8W4 场景支持 UINT64"的来源。麒麟配置（`GetKirinCoreConfig`）只保留前两列，即只支持 A8W8。

### 3.2 Tiling 模板划分表

见 §2.3 的 key 表。host 侧由 `SetTilingKey(context, isSplitWorkSpace, isA8W4MSD)`（`grouped_matmul_swiglu_quant_tiling.cpp:106-118`）按"A8W4 优先、其次 split、最后普通"的顺序设置 key，三条分支都调用 `SetScheduleMode(BATCH_MODE_SCHEDULE)`。顺带一提：该函数里 A8W4 分支的注释写着"tiling_key使用4"，但常量 `A8W4_MSD_TILING_KEY_MODE` 的值是 2（tiling.h:84），UT 里 `expectTilingKey = 2` 也印证了这一点——以代码为准。

### 3.3 用 §1.3 的 shape 算一遍 tiling

**Cube 分块**。device 侧常量 `SINGLE_CORE_M = 128`、`SINGLE_CORE_N = 256`（`op_kernel/grouped_matmul_swiglu_quant_utils.h:50-51`），每个专家的 `[M_i, N]` 被切成 `ceil(M_i/128) × ceil(N/256)` 个块，N = 8192 时固定是 32 列：

| 专家 | M_i | M 方向块数 | 块数 | 尾块行数 |
|---|---|---|---|---|
| 0 | 96 | 1 | 32 | — |
| 1 | 112 | 1 | 32 | — |
| 2 | 120 | 1 | 32 | — |
| 3 | 128 | 1 | 32 | — |
| 4 | 128 | 1 | 32 | — |
| 5 | 136 | 2 | 64 | 8 |
| 6 | 144 | 2 | 64 | 16 |
| 7 | 160 | 2 | 64 | 32 |
| 合计 | 1024 | | **352** | |

20 个 Cube 核平铺 352 块：12 个核各 18 块、8 个核各 17 块（§4.3.1 会讲这个"平铺"是怎么不跨组空闲地实现的）。注意专家 5 的第二个 M 块只有 8 行有效数据，128 行的 baseM 只用了 6.25%——每组 M 越小、越不整除 128，尾块浪费越明显，这是 Grouped GEMM 在小批量下的固有代价。

**Vector 每次处理几行**。host 用 `CalMaxRowInUb` 按 UB 容量反推：

```cpp
// gmm/grouped_matmul_swiglu_quant/op_host/grouped_matmul_swiglu_quant_tiling.cpp:82-104（有删节）
static int64_t CalMaxRowInUb(const gert::TilingContext *context, const uint64_t ubSize, const uint64_t n)
{
    uint64_t tmpBufSize = (n / SWIGLU_REDUCE_FACTOR) * FP32_DTYPE_SIZE;        // SwiGLU 的工作区: N/2 个 fp32
    uint64_t perchannleBufSize = n * FP32_DTYPE_SIZE * DOUBLE_BUFFER;          // per-channel scale: 2 × N 个 fp32
    uint64_t reduceMaxResBufSize = BLOCK_BYTE;                                 // ReduceMax 结果 32B
    uint64_t reduceMaxTmpBufSize = BLOCK_BYTE;                                 // ReduceMax 临时 32B
    const uint64_t CONSTANT_TERM = 64;
    int64_t remainUbSize = ubSize - tmpBufSize - perchannleBufSize - reduceMaxResBufSize - reduceMaxTmpBufSize;
    int64_t maxRowInUb =
        remainUbSize / (n * INT32_DTYPE_SIZE + n / SWIGLU_REDUCE_FACTOR + FP32_DTYPE_SIZE) / DOUBLE_BUFFER;
    int64_t curUb = DOUBLE_BUFFER * (maxRowInUb * (INT32_DTYPE_SIZE * n + n / SWIGLU_REDUCE_FACTOR) +
                                     AlignUp(maxRowInUb, FP32_BLOCK_SIZE) * FP32_DTYPE_SIZE);
    if (curUb > remainUbSize) {
        maxRowInUb = (remainUbSize - CONSTANT_TERM) /
                     (n * INT32_DTYPE_SIZE + n / SWIGLU_REDUCE_FACTOR + FP32_DTYPE_SIZE) / DOUBLE_BUFFER;
    }
    if (maxRowInUb < 1) { // 源码注释: when n > (ubSize - 72) / 19 = 10330, maxRowInUb < 1
        OP_LOGE(context->GetNodeName(), "GMM_SWIGLU_QUANT TILING: n should not be greater than 10240, now is %lu\n", n);
    }
    return maxRowInUb;
}
```

每行的开销是 `N × 4`（int32 的 MatMul 结果）+ `N/2`（int8 的量化输出）+ `4`（一个 fp32 scale），再乘双缓冲。代入 N = 8192、UB = 192 KB：固定开销 = SwiGLU 工作区 4096 × 4 = 16 KB + per-channel scale 8192 × 4 × 2 = 64 KB + ReduceMax 64 B，剩余 192 − 16 − 64 = **112 KB**；每行开销 (8192 × 4 + 4096 + 4) × 2 = 73 736 B ≈ 72 KB，112 KB / 72 KB 取整得 1 行；校验 2 × (1 × 36 864 + 8 × 4) = 73 792 B ≤ 114 624 B 成立 → **`maxProcessRowNum = 1`**。

也就是说，在 N = 8192 下每个 Vector 核一次只处理一行。这不是实现偷懒，而是数学上就放不下两行：一行的 int32 结果 32 KB、per-channel scale 32 KB，双缓冲一乘就接近 192 KB 了；作为对照，N = 4096 时同样的公式算出 4 行。

**workspace 上限 mLimit 与 key 选择**：

```cpp
// gmm/grouped_matmul_swiglu_quant/op_host/grouped_matmul_swiglu_quant_tiling.cpp:205-232（有删节）
int64_t usrWorkspaceLimit = USER_WORKSPACE_LIMIT;                       // 64 MB
int64_t mLimit = 0;
if (isA8W4MSD) {
    mLimit = ((usrWorkspaceLimit / DOUBLE_WORKSPACE_SPLIT) / (k * sizeof(int8_t) + DOUBLE_ROW * n * sizeof(half)));
} else {
    mLimit = ((usrWorkspaceLimit / DOUBLE_WORKSPACE_SPLIT) / INT32_DTYPE_SIZE) / n;
}
// ...
tilingData.gmmSwigluBaseParams.set_mLimit(mLimit);
if (isA8W4MSD) {
    // ... 省略：A8W4 的两段 workspace 偏移与大小 ...
} else {
    int workSpaceMTemp = (mLimit * DOUBLE_WORKSPACE_SPLIT > m ? m : mLimit * DOUBLE_WORKSPACE_SPLIT);
    tilingData.gmmSwigluBaseParams.set_workSpaceOffset1(0);
    tilingData.gmmSwigluBaseParams.set_workSpaceOffset2(0);
    workspaceSizes[0] = SYS_WORKSPACE_SIZE + (workSpaceMTemp * n * sizeof(int32_t));
}
bool isSplitWorkSpace = m > mLimit * DOUBLE_WORKSPACE_SPLIT;
```

A8W8 路径：`mLimit = (64 MB / 2) / 4 / N`，即"用户 workspace 的一半能装多少行 int32 结果"。代入 N = 8192：32 MB / 4 / 8192 = **1024 行**。`M = 1024 ≤ 2 × 1024`，所以不拆分，走 key 0。

### 3.4 workspace 大小

key 0 的 workspace = 16 MB 系统预留 + `min(2 × mLimit, M) × N × 4` = 16 MB + 1024 × 8192 × 4 B = 16 MB + 32 MB = **48 MB**（50 331 648 B）。这 32 MB 就是 §1.3 表格里的 INT32 中间量 `[1024, 8192]`：Cube 把它写进 workspace，Vector 再从 workspace 读——Cube 与 Vector 之间没有直接的 UB 通路，GM 上的 workspace 是它们唯一的交接区。

如果 M 更大（例如 M = 4096），`isSplitWorkSpace` 为真，走 key 1：每轮只算 `mLimit = 1024` 行，workspace 申请 `2 × 1024 × 8192 × 4 = 64 MB`（两块交替），而不再是 `4096 × 8192 × 4 = 128 MB`。这就是 `USER_WORKSPACE_LIMIT = 64 MB` 的意义：**把 workspace 占用封顶在 64 MB，代价是多几轮 Cube-Vector 同步**。仓库 UT 的三个用例期望的 workspace 分别是 16 809 984 B（M = 16，N = 512）、17 039 360 B（M = 1024，N = 4096）和 83 885 056 B（A8W4，M = 1024，N = 4096），可以对照理解。

## 4. Device 侧：Kernel 设计

### 4.1 kernel 入口与按 key 分发

```cpp
// gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant.cpp:64-102（有删节）
extern "C" __global__ __aicore__ void grouped_matmul_swiglu_quant(GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale,
                                                                  GM_ADDR xScale, GM_ADDR weightAssistanceMatrix,
                                                                  GM_ADDR groupList, GM_ADDR y, GM_ADDR yScale,
                                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe tPipe;
    AscendCUtils::SetOverflow(1);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);        // 1 个 Cube 核 + 2 个 Vector 核为一组
    GM_ADDR user1 = GetUserWorkspace(workspace);
#if defined(GMM_SWIGLU_QUANT_A8W8)
    if (TILING_KEY_IS(0)) { // antiquant msd
        KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_2);
        GMM_CV_SPLIT_IMP(GMMSwigluCompute, DTYPE_WEIGHT_SCALE, false, false, false);
    } else if (TILING_KEY_IS(1)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
        GMM_CV_SPLIT_IMP(GMMSwigluSplitWorkSpaceCompute, DTYPE_WEIGHT_SCALE, false, false, false);
    }
#elif defined(GMM_SWIGLU_QUANT_A8W4_MSD)
    if (TILING_KEY_IS(2)) {
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
        GMM_CV_SPLIT_IMP_A8W4_MSD(GMMSwigluQuantPipelineSchedule, DTYPE_WEIGHT_SCALE, false, false, false);
    }
#endif
}
```

三个要点：

- **`KERNEL_TYPE_MIX_AIC_1_2`**：混合核模式，每个 Cube 核（AIC）配 2 个 Vector 核（AIV）。host 的 `SetBlockDim(20)` 启动 20 个 AIC，框架会同时拉起 40 个 AIV；kernel 内用 `if ASCEND_IS_AIC { ... }` / `if ASCEND_IS_AIV { ... }` 让同一份代码在两种核上各走各的分支。
- **编译期分型**：`GMM_SWIGLU_QUANT_A8W8` / `GMM_SWIGLU_QUANT_A8W4_MSD` 由 `utils.h:22-32` 根据 `ORIG_DTYPE_X` / `ORIG_DTYPE_WEIGHT` 宏在编译期决定——A8W8 和 A8W4 是两个不同的二进制，而不是运行时判断。条件还限定了 `__CCE_AICORE__ == 220`，即只有 A2 / A3 走这套实现。
- **MatMul 类型**（宏 `GMM_CV_SPLIT_IMP` 内）：`xType` 是 GM / ND / `DTYPE_X`，`weightType` 是 GM / **NZ** / `DTYPE_WEIGHT`，`yType` 是 GM / ND / **int32_t**。输出直接落 GM，不经 L0C→UB 的 Fixpipe 路径。

### 4.2 数据流

```mermaid
flowchart LR
    subgraph GM["GM"]
        XG["x INT8 [1024, 4096]"]
        WG["weight NZ INT8 [8, 256, 256, 16, 32]"]
        WSG["weight_scale FP32 [8, 8192]"]
        XSG["x_scale FP32 [1024]"]
        GL["group_list INT64 [8]"]
        WS["workspace: int32 [1024, 8192] 32MB"]
        YG["y INT8 [1024, 4096]"]
        YSG["y_scale FP32 [1024]"]
    end

    subgraph CUBE["Cube 核 x20 (AIC)"]
        MM["MatMul: 128x256x4096 分块, int8 x int8 累加成 int32"]
    end

    subgraph VEC["Vector 核 x40 (AIV)"]
        CI["DataCopyPad 一行 32KB int32 进 UB"]
        CAST["Cast int32 到 fp32, 原地"]
        XS["Muls: 乘 x_scale, 整行一个标量"]
        WS2["Mul: 乘 weight_scale, 逐列"]
        SW["SwiGLU: gate 乘 swish(act)"]
        RM["Abs + ReduceMax 得 max"]
        QT["scale = max/127, 乘 127/max, Cast 到 int8"]
        CO["写回 y 一行 4KB + y_scale 一个值"]
    end

    XG --> MM
    WG --> MM
    GL --> MM
    MM --> WS
    WS --> CI
    XSG --> XS
    WSG --> WS2
    CI --> CAST --> XS --> WS2 --> SW --> RM --> QT --> CO
    CO --> YG
    CO --> YSG
```

整条流水里 Cube 和 Vector 的分界线是 workspace 上的那块 int32 区域和一次 `SyncAll`：Cube 侧 `CubeProcess` 结尾 `SyncAll<false>()`，Vector 侧 `VecProcess` 开头也 `SyncAll<false>()`——两边都到齐后才放行。key 0 的实现是"先全部算、再全部处理"，没有逐块流水；逐块流水在 key 1 里（§5）。

### 4.3 核心计算步骤

#### 4.3.1 Cube：跨组平铺调度

```cpp
// gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant.h:232-262（有删节）
__aicore__ inline void GMMSwigluCompute<mmType, sync, CHANNELDTYPE>::CubeProcess(MNConfig &mnConfig)
{
    if ASCEND_IS_AIC {
        preOffset = 0;
        int32_t prevSplitValue = 0;
        for (uint32_t groupIdx = 0, count = 0; groupIdx < gmmSwiglu->groupListLen; ++groupIdx) {
            UpdateMnConfig(mnConfig);                                        // 基址指针前移到本组
            int32_t currSplitValue = static_cast<int32_t>(groupListGM.GetValue(groupIdx));
            int32_t splitValue = currSplitValue - prevSplitValue;            // 本组行数 M_i
            prevSplitValue = currSplitValue;
            SetMNConfig(splitValue, groupIdx, mnConfig);
            if (mnConfig.m <= 0 || mnConfig.k <= 0 || mnConfig.n <= 0) {
                continue;                                                    // 空组跳过
            }
            mnConfig.blockDimM = Ceil(mnConfig.m, mnConfig.singleM);         // ceil(M_i / 128)
            mnConfig.blockDimN = Ceil(mnConfig.n, mnConfig.singleN);         // ceil(N / 256) = 32

            uint32_t curCount = count + mnConfig.blockDimM * mnConfig.blockDimN;
            uint32_t curBlock = blockIdx >= count ? blockIdx : blockIdx + gmmBaseParams->coreNum;
            uint32_t thresholdM_dimN = THRESHOLD_BLOCK_NUM * mnConfig.blockDimN;

            while (curBlock < curCount) {
                MNBlockIdxCompute(mnConfig, curBlock, count, thresholdM_dimN);
                MMCompute(groupIdx, mnConfig, blockIdx);
                curBlock += aicCoreNum;
            }
            count = curCount % gmmBaseParams->coreNum;
        }
        SyncAll<false>();
    }
}
```

关键是 `count` 这个变量：它记录"前面所有组的块数对 20 取余"的结果。进入新组时，编号 `< count` 的核先"欠"一块（`curBlock = blockIdx + coreNum`），其余核从 `blockIdx` 开始——于是上一组末尾没分完的余数和这一组的头几块被拼成完整的一轮，**没有任何一个核在组与组之间空转**。用 §3.3 的数字：专家 0–4 各 32 块，依次累加 `count = 32 % 20 = 12`、`64 % 20 = 4`、`96 % 20 = 16`……最后 352 块在 20 个核上严格平铺成 18 / 17 块。`MNBlockIdxCompute` 再把平铺编号还原成 `(mIdx, nIdx) = ((curBlock - count) / blockDimN, (curBlock - count) % blockDimN)`。

`MMCompute`（第 159-182 行）做的事是把这一块的 A / B 指针摆好：`xGM` 从 `xBaseOffset + mIdx × singleM × K` 起，`weightGM` 从 `wBaseOffset + tailN × AlignUp<16>(K)` 起（NZ 格式按 16×32 的小块排布，所以 N 方向偏移要乘 `AlignUp<16>(K)`），然后 `mm.SetSingleShape(curSingleM, curSingleN, k)` 告诉 MatMul 这一块的真实行数（尾块只有 8 / 16 / 32 行时按真实值算），`IterateAll` 把 int32 结果写到 `workspace[yBaseOffset + mIdx × singleM × N + tailN]`。还有一行值得注意：当 `blockDimM == 1`（本组只有一行 M 块）时 `weightGM.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE)`——代码没有注释原因，推测是这种情况下权重块只被用一次、放进 L2 只会挤掉别的数据（推测，待确认）。

#### 4.3.2 Vector：按行切分，拷入时乘 x_scale

```cpp
// gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant.h:316-365（有删节）
__aicore__ inline void GMMSwigluCompute<mmType, sync, CHANNELDTYPE>::UpdateVecConfig(uint32_t blockIdx,
                                                                                      VecConfig &vecConfig)
{
    // 第一步 读取grouplist reduceSum 计算总数据个数
    int64_t prevM = 0;
    for (uint32_t groupIdx = 0; groupIdx < gmmSwiglu->groupListLen; groupIdx++) {
        int64_t currM = groupListGM.GetValue(groupIdx);
        int64_t tempM = currM - prevM;
        prevM = currM;
        vecConfig.M += tempM;                                            // M = group_list[-1]
    }
    // 第二步 计算分核
    uint32_t eachCoreTaskNum = (vecConfig.M + aivCoreNum - 1) / aivCoreNum;
    vecConfig.usedCoreNum = vecConfig.M >= aivCoreNum ? aivCoreNum : vecConfig.M;
    uint32_t tailCoreIdx = vecConfig.M - (eachCoreTaskNum - 1) * vecConfig.usedCoreNum;
    vecConfig.taskNum = blockIdx < tailCoreIdx ? eachCoreTaskNum : eachCoreTaskNum - 1;
    vecConfig.startIdx =
        blockIdx < tailCoreIdx ? eachCoreTaskNum * blockIdx : ((eachCoreTaskNum - 1) * blockIdx + tailCoreIdx);
    // ... 省略：根据 startIdx 落在哪个组, 初始化 curGroupIdx / nextUpadteInterVal ...
    // 第三步 计算总数据量
    vecConfig.outLoopNum = (vecConfig.taskNum + gmmSwiglu->maxProcessRowNum - 1) / gmmSwiglu->maxProcessRowNum;
    vecConfig.tailLoopNum = vecConfig.taskNum % gmmSwiglu->maxProcessRowNum ? /* ... */ : gmmSwiglu->maxProcessRowNum;
    // 第四步 申请空间: mmOutQueue / perChannelScaleInQueue / quantOutQueue / quantScaleOutQueue / reduceWorkspace
    //     五块缓冲区的大小公式见 §4.5 的表
}
```

Vector 侧不看专家，只看行：把 `M = 1024` 行平均分给 40 个 AIV，`eachCoreTaskNum = ceil(1024/40) = 26`，`tailCoreIdx = 1024 − 25 × 40 = 24`——编号 0–23 的核各处理 26 行，24–39 的核各处理 25 行（24 × 26 + 16 × 25 = 1024）。这就是第 01 篇讲过的 former / tail 分核，只是换了变量名。因为 `maxProcessRowNum = 1`，`outLoopNum = taskNum`、每次内层只有 1 行，双缓冲在这里实际上退化成单缓冲使用。

```cpp
// gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant.h:367-399（有删节）
__aicore__ inline void GMMSwigluCompute<mmType, sync, CHANNELDTYPE>::customDataCopyIn(uint32_t outLoopIdx,
                                                                                       VecConfig &vecConfig)
{
    LocalTensor<int32_t> _inMMLocal_0 = mmOutQueue.DeQue<int32_t>();
    DataCopyExtParams copyParams_0{1, static_cast<uint32_t>(vecConfig.innerLoopNum * gmmSwiglu->tokenLen * sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(_inMMLocal_0, mmOutGM[vecConfig.curOffset], copyParams_0, /* padParams */ {false, 0, 0, 0});  // ① 搬 int32
    mmOutQueue.EnQue(_inMMLocal_0);
    LocalTensor<int32_t> _inMMLocal_1 = mmOutQueue.DeQue<int32_t>();
    Cast(_inMMLocal_1.ReinterpretCast<float>(), _inMMLocal_1, RoundMode::CAST_NONE,                      // ② 原地转 fp32
         vecConfig.innerLoopNum * gmmSwiglu->tokenLen);
    mmOutQueue.EnQue(_inMMLocal_1);
    LocalTensor<float> _inMMLocal_2 = mmOutQueue.DeQue<float>();
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    for (uint32_t i = 0; i < vecConfig.innerLoopNum; i++) {
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        float scale = perTokenScaleGM.GetValue(vecConfig.curIdx);                    // ③ 标量核读 x_scale[row]
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Muls(_inMMLocal_2[i * gmmSwiglu->tokenLen], _inMMLocal_2[i * gmmSwiglu->tokenLen], scale, gmmSwiglu->tokenLen);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        vecConfig.curIdx++;
    }
    // ... 省略：更新 curOffset, EnQue ...
}
```

反量化的两半被拆在两个地方：**x_scale 在拷入时乘**（上面的 ③，每行一次 `Muls`），**weight_scale 在 Dequant 里乘**（下一小节）。`Cast` 用 `ReinterpretCast<float>()` 把同一块 UB 重新解释成 fp32 后原地转换——int32 和 fp32 都是 4 字节，所以不需要额外缓冲。`SetFlag/WaitFlag<HardEvent::S_V>` 是标量核与向量流水之间的握手：标量核从 GM 读出的 `scale` 必须先对向量流水可见，`Muls` 才能用它。

#### 4.3.3 UpdateChannelScale：按组切换 weight_scale

```cpp
// gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant.h:403-456（有删节）
__aicore__ inline void GMMSwigluCompute<mmType, sync, CHANNELDTYPE>::UpdateChannelScale(uint32_t loopIdx,
                                                                                         VecConfig &vecConfig)
{
    // 更新perChannel
    if (unlikely(vecConfig.nextUpadteInterVal == 0)) {                         // 上一个专家的行用完了
        int64_t loop = gmmSwiglu->groupListLen - vecConfig.curGroupIdx;
        while (loop--) {
            int64_t curTemp = groupListGM.GetValue(vecConfig.curGroupIdx);
            vecConfig.curGroupIdx++;
            int64_t nextTemp = groupListGM.GetValue(vecConfig.curGroupIdx);
            if (nextTemp != curTemp) {                                        // 跳过空组
                vecConfig.nextUpadteInterVal = nextTemp - curTemp;
                break;
            }
        }
        LocalTensor<float> _inChannel = perChannelScaleInQueue.DeQue<float>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(gmmSwiglu->tokenLen * sizeof(DTYPE_CS)), 0, 0, 0};
        DataCopyPadExtParams<DTYPE_CS> padParams{false, 0, 0, 0};
        if constexpr (!IsSameType<DTYPE_CS, float>::value) {                   // BF16 / FP16 先搬到临时区再 Cast
            LocalTensor<DTYPE_CS> dstLocalT = _inChannel.template ReinterpretCast<DTYPE_CS>();
            DataCopyPad(dstLocalT[gmmSwiglu->tokenLen], perChannelScaleGM[vecConfig.curGroupIdx * gmmSwiglu->tokenLen],
                        copyParams, padParams);
            PipeBarrier<PIPE_ALL>();
            Cast(_inChannel, dstLocalT[gmmSwiglu->tokenLen], RoundMode::CAST_NONE, gmmSwiglu->tokenLen);
        } else {
            DataCopyPad(_inChannel, perChannelScaleGM[vecConfig.curGroupIdx * gmmSwiglu->tokenLen], copyParams,
                        padParams);
        }
        PipeBarrier<PIPE_ALL>();
        perChannelScaleInQueue.EnQue(_inChannel);
    }
}

// Dequant: 同文件第 446-456 行
__aicore__ inline void GMMSwigluCompute<mmType, sync, CHANNELDTYPE>::Dequant(uint32_t loopIdx, VecConfig &vecConfig)
{
    // perChanelScale * perTokenScale
    LocalTensor<float> mmLocal = mmOutQueue.DeQue<float>();
    LocalTensor<float> perChannelLocal = perChannelScaleInQueue.DeQue<float>();
    Mul(mmLocal[loopIdx * gmmSwiglu->tokenLen], mmLocal[loopIdx * gmmSwiglu->tokenLen], perChannelLocal,
        gmmSwiglu->tokenLen);                                                 // 整行 8192 个元素逐列乘
    vecConfig.nextUpadteInterVal--;                                           // 本专家还剩几行
    mmOutQueue.EnQue(mmLocal);
    perChannelScaleInQueue.EnQue(perChannelLocal);
}
```

`nextUpadteInterVal` 是"当前专家还剩多少行没处理"的计数器：每做一行 `Dequant` 减一，减到 0 才去 GM 重新搬一份 `weight_scale[curGroupIdx]`。一个专家的 per-channel scale 在 UB 里被它名下所有行复用，搬一次用 $M_i$ 次。BF16 / FP16 的 scale 先搬到 `perChannelScaleInQueue` 的后半段（`dstLocalT[tokenLen]`），再 `Cast` 到前半段——这也是 host 侧 `perchannelBufSize` 要按 2 份算的原因之一。

两个 scale 的广播方向可以用一张图说清楚：

```mermaid
flowchart LR
    subgraph ROW["一行的中间量 C[r, 0..8191]"]
        direction LR
        C1["C[r,0]"] --- C2["C[r,1]"] --- C3["..."] --- C4["C[r,8191]"]
    end
    XS["x_scale[r]: 一个标量, Muls 整行"] --> C1
    XS --> C4
    subgraph WS["weight_scale[g, 0..8191]: 8192 个 fp32, 逐列 Mul"]
        direction LR
        W1["w[0]"] --- W2["w[1]"] --- W3["..."] --- W4["w[8191]"]
    end
    W1 --> C1
    W2 --> C2
    W4 --> C4
```

per-token scale 是"一行一个数"，所以用 `Muls`（乘标量）；per-channel scale 是"一列一个数"，所以用 `Mul`（逐元素）。同一个专家的所有行共享同一份 `weight_scale[g]`，换专家时才重新搬。

#### 4.3.4 SwiGLU：前半 act、后半 gate

```cpp
// gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant.h:458-474
__aicore__ inline void GMMSwigluCompute<mmType, sync, CHANNELDTYPE>::Swiglu(uint32_t loopIdx)
{
    // 高阶API swiglu
    LocalTensor<float> _inMMLocal = mmOutQueue.DeQue<float>();
    float beta = 1.0f;
    LocalTensor<float> workspaceLocal = reduceWorkspace.Get<float>();
    LocalTensor<float> src0Local =
        _inMMLocal[loopIdx * gmmSwiglu->tokenLen + gmmSwiglu->tokenLen / SWIGLU_REDUCE_FACTOR];   // 后半区 [4096, 8192)
    LocalTensor<float> src1Local = _inMMLocal[loopIdx * gmmSwiglu->tokenLen];                       // 前半区 [0, 4096)
    SwiGLU<float, false>(workspaceLocal, src0Local, src1Local, beta, gmmSwiglu->tokenLen / SWIGLU_REDUCE_FACTOR);
    PipeBarrier<PIPE_ALL>();
    DataCopyParams repeatParams{1, static_cast<uint16_t>((gmmSwiglu->tokenLen / SWIGLU_REDUCE_FACTOR) / ALIGN_8_ELE), 0,
                                0};
    DataCopy(_inMMLocal[loopIdx * gmmSwiglu->tokenLen], workspaceLocal, repeatParams);              // 结果写回前半区
    mmOutQueue.EnQue(_inMMLocal);
}
```

Ascend C 高阶 API `SwiGLU(dst, src0, src1, beta, count)` 的语义是 `dst = src0 ⊙ swish(beta × src1)`（CANN 头文件 `impl/adv_api/detail/activation/swiglu/swiglu_common_impl.h` 的实现注释写明"Calculate dstTensor = Swish(srcTensor1)"再"srcTensor0 Mul dstTensor"）。代回代码：`src0` 是后半区、`src1` 是前半区，所以结果是 **后半区 × swish(前半区)**，即 README 公式里的 $gate_i \odot \mathrm{Swish}(C_{i,act})$。4096 个 fp32 的结果写回前半区，后半区随后被 Quant 当作 `|S|` 的临时区复用——UB 里始终只有一行 N 个 fp32。

<div style="display:flex;gap:4px;align-items:center;margin:8px 0;">
  <span style="background:#e8f5e9;padding:6px 12px;border-radius:4px;">act = C[r, 0:4096]<br/>来自 W[:, 0:4096]</span>
  <span style="background:#fce4ec;padding:6px 12px;border-radius:4px;">gate = C[r, 4096:8192]<br/>来自 W[:, 4096:8192]</span>
  <span style="font-size:1.4em;margin:0 6px;">→</span>
  <span style="background:#fff8e1;padding:6px 12px;border-radius:4px;">S[r, 0:4096] = gate ⊙ swish(act)<br/>写回前半区</span>
</div>

权重的列顺序因此是有讲究的：离线量化打包时必须把"过 Swish 的那半"放在 `[0, N/2)`、"线性相乘的那半"放在 `[N/2, N)`，否则结果就错了。

#### 4.3.5 Quant：Abs → ReduceMax → 除 127 → 取倒数 → Cast

```cpp
// gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant.h:476-513（有删节）
__aicore__ inline void GMMSwigluCompute<mmType, sync, CHANNELDTYPE>::Quant(uint32_t loopIdx)
{
    LocalTensor<float> _inMMLocal = mmOutQueue.DeQue<float>();
    uint64_t preOffset = loopIdx * gmmSwiglu->tokenLen;
    uint64_t halfTokenLen = gmmSwiglu->tokenLen / BISECT;
    Abs(_inMMLocal[preOffset + gmmSwiglu->tokenLen / BISECT], _inMMLocal[preOffset], halfTokenLen);   // |S| 放后半区
    PipeBarrier<PIPE_V>();
    // reduceMax
    LocalTensor<float> workLocal = reduceWorkspace.Get<float>(halfTokenLen);
    LocalTensor<float> reduceResLocal =
        reduceWorkspace.GetWithOffset<float>(FLOAT_UB_BLOCK_UNIT_SIZE, halfTokenLen * sizeof(float));
    LocalTensor<float> reduceTmpLocal = reduceWorkspace.GetWithOffset<float>(
        FLOAT_UB_BLOCK_UNIT_SIZE, halfTokenLen * sizeof(float) + UB_BLOCK_UNIT_SIZE);
    ReduceMaxTemplate(reduceResLocal, workLocal, _inMMLocal[preOffset + gmmSwiglu->tokenLen / BISECT], reduceTmpLocal,
                      static_cast<uint32_t>(halfTokenLen));

    int32_t eventIdVToS = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    float quantScale = reduceResLocal.GetValue(0) / QUANT_SCALE_INT8;          // scale = max(|S|) / 127
    LocalTensor<float> quantScaleLocal = quantScaleOutQueue.DeQue<float>();
    quantScaleLocal.SetValue(loopIdx, quantScale);                             // 写到 y_scale[row]
    quantScale = 1 / quantScale;                                               // 标量核算倒数
    int32_t eventIdSToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::S_V>(eventIdSToV);
    Muls(_inMMLocal[preOffset], _inMMLocal[preOffset], quantScale, halfTokenLen);   // S × (127 / max)
    PipeBarrier<PIPE_V>();
    LocalTensor<int8_t> quantLocal = quantOutQueue.DeQue<int8_t>();
    // ... 省略: dstTempOffset / srcTempOffset / tempCount 的计算 ...
    LocalTensor<int8_t> castSpace = reduceWorkspace.Get<int8_t>(UB_BLOCK_UNIT_SIZE);
    CastFp32ToInt8Template(quantLocal, _inMMLocal, castSpace, dstTempOffset, srcTempOffset, tempCount);
    mmOutQueue.EnQue(_inMMLocal);
    quantOutQueue.EnQue(quantLocal);
}
```

几个实现细节：

- **ReduceMax 的输入长度是 N/2 = 4096**。`ReduceMaxTemplate`（utils.h:278-306）以 4096 为界：`count ≤ 4096` 走 `ReduceMaxSmall`（`WholeReduceMax` 两级归约），更大时先做两级 `BlockReduceMax` 再 `WholeReduceMax`。我们的例子正好卡在边界上，走的是小路径；utils.h 的注释写明本算子 N 在 `[32, 10240]`，对应 `count` 在 `[16, 5120]`。
- **scale 的倒数在标量核上算**（`quantScale = 1 / quantScale`），不在向量流水里做 `Reciprocal`——每行只有一次除法，标量核更省事。写入 `y_scale` 的是倒数之前的值 `max/127`，下游用它来反量化：$\hat{S} = y \times y\_scale$。
- **量化公式是乘倒数而不是除**：$S / (max/127) = S \times (127/max)$，向量指令只有 `Muls`，所以先在标量核把除法变成倒数。
- **Cast 到 INT8 分两步**：

```cpp
// gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant_utils.h:308-328
__aicore__ inline void CastFp32ToInt8Template(LocalTensor<int8_t> &dstLocal, LocalTensor<float> &srcLocal,
                                               LocalTensor<int8_t> &oneBlockWorkspace, int32_t dstOffset,
                                               int32_t srcOffset, int32_t count)
{
    Cast(srcLocal[srcOffset].ReinterpretCast<half>(), srcLocal[srcOffset], RoundMode::CAST_RINT, count);  // fp32 → fp16
    PipeBarrier<PIPE_V>();
    if ((dstOffset & MOD_32_MASK) == 0) {
        Cast(dstLocal[dstOffset], srcLocal[srcOffset].ReinterpretCast<half>(), RoundMode::CAST_RINT, count);  // fp16 → int8
    } else if ((dstOffset & MOD_16_MASK) == 0) {
        Cast(dstLocal[dstOffset + ALIGN_16_ELE], srcLocal[srcOffset + ALIGN_8_ELE].ReinterpretCast<half>(),
             RoundMode::CAST_RINT, count - ALIGN_16_ELE);
        PipeBarrier<PIPE_V>();
        Cast(oneBlockWorkspace, srcLocal[srcOffset].ReinterpretCast<half>(), RoundMode::CAST_RINT, ALIGN_16_ELE);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < ALIGN_16_ELE; i++) {                 // 头 16 个字节逐个搬运, 保证目的地址 32B 对齐
            int8_t temp = oneBlockWorkspace.GetValue(i);
            dstLocal.SetValue(dstOffset + i, temp);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
```

先 `CAST_RINT` 到 fp16、再 `CAST_RINT` 到 int8，两次都取"舍入到最近整数"，对应 README 里的 $\lfloor \cdot \rceil$。走 fp16 中转的原因代码没有说明（是否因为该架构的 Cast 不支持 fp32 直接到 int8，待确认）；数值上，量化后的值域是 $[-127, 127]$，fp16 在这个范围内能精确表示所有整数和 .5 分数，所以中转不引入额外误差。两个分支处理的是 `quantLocal` 里目的地址不是 32 B 对齐的情况：int8 一行 4096 B，`maxProcessRowNum = 1` 时每行的 `dstOffset = 0`，走第一个分支。**代码里没有显式的 clamp（`Max`/`Min` 到 ±127）**：因为乘的系数是 `127/max`，最大值恰好映射到 127，数学上不需要截断；至于 Cast 对越界值的饱和行为、以及某一行 `max = 0` 时 `1/0` 的后果，代码中未见保护，本文无法从仓库内确认（待确认）。

### 4.4 用 §1.3 的 shape 走一遍单个核的执行

**一个 Cube 核（例如 blockIdx = 0）**：按 §4.3.1 的平铺规则分到 18 个块，每块是 `128 × 256 × 4096` 的 INT8 乘加（尾块按真实行数）。每块要从 GM 读 A 块 `128 × 4096 = 512 KB`、B 块 `4096 × 256 = 1 MB`（NZ 格式），向 workspace 写 `128 × 256 × 4 = 128 KB` 的 int32。18 块合计读约 27 MB、写 2.25 MB。20 个核加起来就是 352 块、34.4 G 次乘加、workspace 写入 32 MB。

**一个 Vector 核（例如 blockIdx = 0，分到 26 行）**：每行经历

| 步骤 | 操作 | 数据量 |
|---|---|---|
| 拷入 | `DataCopyPad` int32 → UB | 32 KB |
| 转型 | `Cast` int32 → fp32，原地 | 8192 个元素 |
| 乘 x_scale | 标量核 `GetValue` + `Muls` | 8192 个元素 |
| 换组时 | `DataCopyPad` weight_scale[g] 8192 个 fp32 | 32 KB（仅在进入新专家时） |
| 反量化 | `Mul` 逐列 | 8192 个元素 |
| SwiGLU | 高阶 API，4096 个元素 | 结果 4096 个 fp32 |
| ReduceMax | `Abs` 4096 + `WholeReduceMax` 两级 | 4096 个元素 |
| 量化 | `GetValue` + 除法 + `Muls` + 两次 `Cast` | 4096 个元素 → 4096 B |
| 写回 | `DataCopyPad` y 一行 + y_scale 一个值 | 4 KB + 4 B |

26 行就是 26 次这样的循环：读 26 × 32 KB = 832 KB 的 int32、写 26 × 4 KB = 104 KB 的 int8。因为 `maxProcessRowNum = 1`，`outLoopNum = 26`、`innerLoopNum = 1`，第 4.3.2 节申请的双缓冲 `mmOutQueue` 实际只用到一半。另外要注意，这 26 行可能跨越多个专家：`UpdateVecConfig` 算出的 `startIdx` 落在哪个组，就先预取哪个组的 `weight_scale`（`PreLoadTokenAndChannel`），之后靠 `nextUpadteInterVal` 计数换组。

### 4.5 内存管理与 UB 容量验证

按 `UpdateVecConfig` 第四步的 5 次 `InitBuffer`（`grouped_matmul_swiglu_quant.h:356-364`）逐项计算（`maxProcessRowNum = 1`，N = 8192）：

| 缓冲区 | 公式 | 字节数 | 说明 |
|---|---|---|---|
| `mmOutQueue` | 2 × 1 × 8192 × 4 | 65 536 | int32 结果，原地 Cast 成 fp32 后继续用 |
| `perChannelScaleInQueue` | 2 × 8192 × 4 | 65 536 | fp32 scale；BF16 / FP16 时后半段作 Cast 的落点 |
| `quantOutQueue` | 2 × 1 × 8192 / 2 × 1 | 8 192 | int8 输出 |
| `quantScaleOutQueue` | 2 × AlignUp(1, 8) × 4 | 64 | 每行的 y_scale，按 8 元素对齐 |
| `reduceWorkspace` | 4096 × 4 + 32 + 32 | 16 448 | SwiGLU 工作区 + ReduceMax 结果与临时 |
| **合计** | | **155 776 B ≈ 152.1 KB** | ≤ 192 KB ✓ |

对照 host 侧 `CalMaxRowInUb` 的预算：固定项 16 KB + 64 KB + 64 B = 80 KB，剩余 112 KB，每行 72 KB，1 行刚好放得下、2 行放不下——host 和 device 两边的算法是一致的。剩余的约 40 KB 是 `DOUBLE_BUFFER` 之外的余量；如果想一次处理更多行，最直接的办法是把 `perChannelScaleInQueue` 的双缓冲改成单缓冲（它每换一个组才更新一次），省下的 32 KB 够再放 1 行的 int8 输出和 scale——这是读代码时可以带着的优化思路，本文没有验证其正确性。

## 5. 性能设计

**Cube 与 Vector 的分工**。Cube 只做整数乘加，INT8 输入、INT32 输出；所有浮点运算（两次 scale 乘法、Swish 的 exp 与除法、Abs、ReduceMax、量化）都在 Vector 上做。Cube 核没有浮点单元，这样分工是硬件结构决定的；融合的意义在于这些浮点运算不需要额外的 kernel 启动和 GM 往返——int32 结果虽然落在 workspace，但反量化、激活、量化在同一轮 Vector 循环里完成，浮点中间量从未离开 UB。

**跨组平铺调度**（§4.3.1）。Grouped GEMM 的经典问题是各组 M 不等，按组轮流分配会让核在组尾空闲。这里用 `count` 把余数带到下一组，352 个块在 20 个核上严格平铺，核间负载差不超过一块。

**per-channel scale 的复用与 UB 复用**（§4.3.3）。一个专家的 `weight_scale[g]` 只搬一次，被该专家的所有行复用；`nextUpadteInterVal` 用一个整数计数器判断何时换组，避免每行都去读 `group_list`。同一行数据在 UB 里也被反复复用：int32 → fp32 的 `Cast` 在同一块缓冲上原地完成，SwiGLU 的结果写回前半区，后半区立即被 `Abs` 当作临时区——一行数据从头到尾只占 `N × 4` 字节，而不是"int32 + fp32 + |S|"三份。

**双 workspace 分轮流水**（key 1，`grouped_matmul_swiglu_quant_split_ws.h:200-292`）。当 M 超过 2 × mLimit 时，把 M 切成多轮，每轮 mLimit 行，交替写入 `mmOutGM1` / `mmOutGM2` 两块 workspace（`workspaceSplitLoopIdx % parallelNum`，`parallelNum = 2`）。Cube 侧从第 3 轮起在开头 `SyncAll`（等 Vector 把两轮前的那块处理完），Vector 侧在倒数第 2 轮之前在结尾 `SyncAll`（等 Cube 把下一块写完）。于是第 i 轮的 Vector 处理与第 i+1 轮的 Cube 计算可以重叠，代价只是多一块 mLimit × N × 4 的 workspace。还额外用 `MTE3_MTE2` / `V_MTE3` 的事件在轮内做了拷出→拷入、向量→拷出的依赖保护。

**A8W4 MSD 三段式**（key 2）。INT4 权重要在 Cube 上算，需要把 INT8 的左矩阵拆成高 4 位和低 4 位两部分，各与 INT4 权重做一次矩阵乘，再把结果按 $C = C_{high} \times 16 + C_{low} + weightAssistMatrix$ 合并（接口文档公式 3.1–3.3）。代码拆成 `GMMA8W4PreProcess`（预处理左矩阵，结果写 workspace 第一段）、`GMMA8W4MidProcess`（Cube 矩阵乘，fp16 结果写 workspace 第二段）、`GMMA8W4PostProcess`（合并、反量化、SwiGLU、量化）三个类，由 `GMMSwigluQuantPipelineSchedule` 编排。host 侧为它固定了 `baseM = 128`、`baseN = 256`、`baseK = 256`、`dbL0B = 2`、`stepKa = stepKb = 4`、`depthA1 = depthB1 = 8`（tiling.cpp:193-204），并要求 `weight_assistance_matrix` 离线算好作为输入。这条路径的细节本文只做概述。

## 6. 调用与测试

### 6.1 aclnn 两段式接口

```cpp
// gmm/grouped_matmul_swiglu_quant/docs/aclnnGroupedMatmulSwigluQuant.md:156-177（签名有换行合并）
aclnnStatus aclnnGroupedMatmulSwigluQuantGetWorkspaceSize(const aclTensor *x, const aclTensor *weight,
  const aclTensor *bias, const aclTensor *offset, const aclTensor *weightScale, const aclTensor *xScale,
  const aclTensor *groupList, aclTensor *output, aclTensor *outputScale, aclTensor *outputOffset,
  uint64_t *workspaceSize, aclOpExecutor **executor);
aclnnStatus aclnnGroupedMatmulSwigluQuant(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
  aclrtStream stream);
```

`examples/test_aclnn_grouped_matmul_swiglu_quant.cpp:148-150` 的调用方式是 A8W8 场景的标准写法：

```cpp
// gmm/grouped_matmul_swiglu_quant/examples/test_aclnn_grouped_matmul_swiglu_quant.cpp:148-150
ret = aclnnGroupedMatmulSwigluQuantGetWorkspaceSize(x, weight, nullptr, nullptr, weightScale, xScale,
                                                    groupList, output, outputScale, nullptr,
                                                    &workspaceSize, &executor);
```

`bias`、`offset`、`outputOffset` 三个位置都传 `nullptr`——它们分别是 A8W4 辅助矩阵、非对称反量化 offset、非对称量化 offset，A8W8 对称量化都用不到。示例的 shape 是 `E = 4, M = 8192, N = 4096, K = 7168`，weight 用 5 维 NZ `{E, N/32, K/16, 16, 32}` 创建、格式 `ACL_FORMAT_FRACTAL_NZ`。

### 6.2 UT 的组织

| 文件 | 测什么 |
|---|---|
| `tests/ut/op_host/test_grouped_matmul_swiglu_quant_tiling.cpp` | 构造 `TilingContext` 跑 tiling，断言 key、tiling data、workspace：用例 1 是 M=16 / N=512 的 key 0，期望 workspace 16 809 984 B；用例 2 是 M=1024 / N=4096 的 key 0，期望 17 039 360 B；用例 3 是 INT4 weight 的 key 2，期望 83 885 056 B |
| `tests/ut/op_host/test_grouped_matmul_swiglu_quant_infershape.cpp` | 输出 shape / dtype 推导 |
| `tests/ut/op_host/op_api/test_aclnn_*.cpp` | aclnn 接口层（含 weight_nz 变体） |
| `tests/ut/op_kernel/test_grouped_matmul_swiglu_quant.cpp` | 用 `ICPU_SET_TILING_KEY` + `ICPU_RUN_KF` 在 20 个 block 上跑 kernel：`test_case_A8W8_tilingkey_0`（M=16, N=512, `maxProcessRowNum=41`）和 `test_case_A8W8_tilingkey_1`（M=16384, N=4096, `maxProcessRowNum=3`，覆盖分轮路径） |

和第 01 篇介绍的 RoPE UT 不同，这里的 kernel UT 只构造随机输入（`gen_data.py`）把 kernel 跑通，**没有 golden 比对**；要验证数值正确性，需要自己按 §1.2 的公式用 NumPy / PyTorch 算参考值。

## 7. 面试与工作中怎么讲这个算子

**Q1：INT8 的 MatMul 结果为什么是 INT32？反量化为什么放在 Vector 上做？**
INT8 × INT8 的乘积范围是 $[-127^2, 127^2]$，沿 K 累加后需要 32 位才装得下；按本算子的 K 上限 65536 算，最大绝对值 $65536 \times 127 \times 127 \approx 1.06 \times 10^9$，小于 $2^{31}$，不会溢出。Cube 核只做整数乘加，没有浮点单元，所以乘 scale、SwiGLU、量化这些浮点运算必须交给 Vector；融合的价值是把它们塞进同一轮 UB 循环，浮点中间量不落 GM。

**Q2：per-token 和 per-channel 的 scale 分别怎么作用？**
`x_scale[M]` 一行一个数，用 `Muls` 乘整行；`weight_scale[E, N]` 一个专家的每列一个数，用 `Mul` 逐列乘。前者每行都要从 GM 读一次，后者每个专家只搬一次进 UB、被该专家的所有行复用，用一个"剩余行数"计数器判断何时换组。

**Q3：输出量化的 scale 怎么算？为什么要取倒数？**
每行取 $\max|S|$，除以 127 得到 `y_scale[row]` 写回；再把倒数 $127/\max$ 作为系数用 `Muls` 乘回去，最后两次 `CAST_RINT`（fp32 → fp16 → int8）得到 INT8。取倒数是因为向量指令只有乘标量、没有逐元素除标量，而每行一次的除法放在标量核上做更便宜。

**Q4：各组 M 不等时，Cube 怎么保证核间负载均衡？**
把所有组的 `ceil(M_i/128) × ceil(N/256)` 个块平铺编号，用 `count` 记录前面各组块数对核数取余的结果，让余数和下一组的头几块拼成完整一轮；20 个核分 352 块就是 12 个核 18 块、8 个核 17 块，没有任何核在组间空转。

**Q5：M 很大、workspace 装不下怎么办？**
host 按 64 MB 上限算出 `mLimit`（本例 1024 行），`M > 2 × mLimit` 时切到 key 1：按 mLimit 分轮，两块 workspace 交替，Cube 算第 i+1 轮时 Vector 处理第 i 轮，用 `SyncAll` 在两头做同步。

**Q6：这个算子和量化感知训练（QAT）有什么关系？**
算子本身不参与训练；它消费的是 QAT 或 PTQ 离线产出的 `weight_scale`（per-channel）和上游动态量化产出的 `x_scale`（per-token）。QAT 的意义在于让权重和 scale 在训练时就适应了 §4.3 那套"乘 scale → round 到 INT8"的量化误差。

## 8. 参考资料

- 仓库与文档：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md) · [算子开发指南](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/develop/aicore_develop_guide.md)
- 本算子：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul_swiglu_quant/README.md) · [aclnn 接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul_swiglu_quant/docs/aclnnGroupedMatmulSwigluQuant.md) · [kernel 主路径](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant.h) · [tiling](https://gitcode.com/cann/ops-transformer/blob/9.0.0/gmm/grouped_matmul_swiglu_quant/op_host/grouped_matmul_swiglu_quant_tiling.cpp)
- 上游算子：[moe_init_routing_quant_v2 README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_init_routing_quant_v2/README.md) · [接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_init_routing_quant_v2/docs/aclnnMoeInitRoutingQuantV2.md)
- 系列前文：第 05 篇 GroupedMatMul（分组调度）、第 08 篇 MoE 重排与合并（permute / unpermute）

<!-- 事实核对记录（写完后 grep 回查，均存在于源码中）
1. tiling key 常量：A8W4_MSD_TILING_KEY_MODE = 2、SPLITWORKSPACE_TILING_KEY_MODE = 1、COMMON_TILING_KEY_MODE = 0 —— gmm/grouped_matmul_swiglu_quant/op_host/grouped_matmul_swiglu_quant_tiling.h:84-86；kernel 入口 TILING_KEY_IS(0)/(1)/(2) —— op_kernel/grouped_matmul_swiglu_quant.cpp:74,82,92
2. scale 参数名与 dtype：Input("weight_scale") DataType {FLOAT, BF16, FLOAT16, UINT64, UINT64}、Input("x_scale") FLOAT、Output("y") INT8、Output("y_scale") FLOAT —— op_host/grouped_matmul_swiglu_quant_def.cpp:31-54
3. tiling 字段：GMMSwigluBaseParams 含 mLimit/workSpaceOffset1/workSpaceOffset2/quantGroupNum，GMMSwiglu 含 maxProcessRowNum/groupListLen/tokenLen —— op_host/grouped_matmul_swiglu_quant_tiling.h:24-45
4. 量化常数：QUANT_SCALE_INT8 = 127.0f；SINGLE_CORE_M = 128、SINGLE_CORE_N = 256；CAST_RINT 两段 Cast fp32→half→int8 —— op_kernel/grouped_matmul_swiglu_quant_utils.h:72,50-51,312-315
5. shape 约束：N 轴长度不能超过 10240、K 轴长度不能超过 65536 —— gmm/grouped_matmul_swiglu_quant/README.md:176-177；接口文档 N ≤ 10240、A8W8 K < 65536 —— docs/aclnnGroupedMatmulSwigluQuant.md:385-388,430-432
6. 核类型与核数：KERNEL_TYPE_MIX_AIC_1_2 —— op_kernel/grouped_matmul_swiglu_quant.cpp:71；aivCoreNum = aicCoreNum * 2 —— op_kernel/grouped_matmul_swiglu_quant.h:108；UT 假设 aicNum_ = 20、ubSize_ = 192*1024 —— tests/ut/op_host/test_grouped_matmul_swiglu_quant_tiling.cpp:38-39
7. SwiGLU 高阶 API 语义 dst = src0 ⊙ swish(beta × src1)：CANN 9.0.0 头文件 impl/adv_api/detail/activation/swiglu/swiglu_common_impl.h:156-183（注释 "Calculate dstTensor = Swish(srcTensor1)" / "srcTensor0 Mul dstTensor"）；调用处 src0 = 后半区、src1 = 前半区 —— op_kernel/grouped_matmul_swiglu_quant.h:465-468
8. moe_init_routing_quant_v2：动态量化 row_max(abs(x))/127、输出 expandedXOut INT8 / dynamicQuantScaleOutOptional FLOAT / expertTokensCountOrCumsumOutOptional INT32 —— moe/moe_init_routing_quant_v2/README.md:62-66,181,195,209；def.cpp Output("expanded_x") DT_INT8 —— op_host/moe_init_routing_quant_v2_def.cpp:47-49
9. workspace：SYS_WORKSPACE_SIZE = 16MB、USER_WORKSPACE_LIMIT = 64MB、mLimit = (64MB/2)/4/N、isSplitWorkSpace = m > mLimit*2 —— op_host/grouped_matmul_swiglu_quant_tiling.h:70-71, tiling.cpp:211,230,232；UT 期望 workspace 16809984 / 17039360 / 83885056 —— tests/ut/op_host/test_grouped_matmul_swiglu_quant_tiling.cpp:69,98,127
待确认项：(a) SetL2CacheHint(CACHE_MODE_DISABLE) 的动机；(b) CastFp32ToInt8Template 走 fp16 中转的原因；(c) max|S| = 0 时 1/quantScale 的行为、Cast 越界饱和行为；(d) group_list INT32→INT64 转换发生在哪一层。
-->