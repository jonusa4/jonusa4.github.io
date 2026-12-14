---
title: ops-transformer 算子精读（04）：MoE 门控与路由——TopK、renorm 与 token 重排的 NPU 实现
date: 2026-12-14 12:00:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, MoE, TopK, Routing]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）阅读源码整理。所有代码片段均直接摘自仓库，文中的文件路径相对于仓库根目录。两个算子合计超过一万行，本文只讲主路径：Host 侧 tiling + 各一条代表性 kernel，其余路径用表格概括。

## 0. 为什么讲这两个算子（岗位视角）

RoPE 那一篇我们看的是一个"纯计算"的融合算子：搬运、乘加、写回，数据布局从头到尾不变。MoE 的门控与路由则完全不同——它们的输出**改变了数据的排列方式**：1024 个 token 经过门控选出专家后，要被重排成"按专家分组"的 2048 行，供后面的 GroupedMatMul 按组做矩阵乘。这意味着算子内部会出现 RoPE 没有的东西：**排序（Sort）、按键值归并（MergeSort）、散射（Scatter）、多核同步**。

| 岗位 JD 关键词 | 本算子对应的技术点 | 本文章节 |
|---|---|---|
| 熟悉 MoE 模型结构 / 专家并行 | gating → topk → routing → grouped matmul 的数据流，`renorm` 两种门控语义 | §1.2 |
| 熟悉 Ascend C 向量指令 | `BlockReduceMax`、`Brcb`、`Sort32`、`MrgSort`、`GatherMask`、`Extract` | §4.3 |
| Tiling 设计能力 | 按"专家数能否整除 8 / k 是否 ≤ 8"选模板；`former / tail` 核切分；UB 预算反推每核行数 | §3 |
| 排序与归约在 NPU 上的实现 | 32 元素硬件排序 + 多路归并；取负把降序变升序的技巧 | §4.3 |
| 多核同步与性能权衡 | 通用模板的 4 步 `SyncAll` vs. 全加载模板的"冗余计算换同步" | §5 |
| 算子精度与确定性 | fp16/bf16 升 fp32 计算 softmax；`-inf` 填充参与排序不影响结果 | §4.3、§4.5 |

先把 MoE 层的整体数据流画出来，本篇的两个算子就是图中的前两个方框：

```mermaid
flowchart LR
    subgraph SG["MoE 层的一次前向（以 tokens=1024, E=8, k=2 为例）"]
        X["GM: x [1024, 1024] token 特征"]
        G["门控网络 MatMul x · W_g [1024, 8]"]
        A["moe_gating_top_k_softmax_v2 本文算子 1"]
        R["moe_init_routing_v2 本文算子 2"]
        M["GroupedMatMul 按专家分组做 FFN"]
        F["moe_finalize_routing 加权合并 top-k 输出"]
        X --> G
        G -->|"logits [1024, 8]"| A
        A -->|"y [1024, 2], expert_idx [1024, 2]"| R
        X -->|"按 expert_idx 复制"| R
        R -->|"expanded_x [2048, 1024], expert_tokens_count_or_cumsum [8]"| M
        M -->|"expert_out [2048, 1024]"| F
        A -->|"y 作为权重"| F
        F -->|"out [1024, 1024]"| OUT["GM: 输出"]
    end
```

两步的分工一句话概括：**gating 决定"每个 token 去哪几个专家、权重多少"（只算 1024×8 的小矩阵，几乎不搬数据）；routing 决定"把这些 token 按专家重新摆好"（要搬 2 MB 的 x，是真正的带宽大户）**。

## 1. 算子是什么

### 1.1 基本信息

| 项目 | `moe_gating_top_k_softmax_v2` | `moe_init_routing_v2` |
|---|---|---|
| 类别 | `moe/` 门控 | `moe/` 路由 |
| 输入 | `x`（float16/bf16/float32，2D 或 3D）、`finished`（可选，bool） | `x`（float16/bf16/float32，2D）、`expert_idx`（int32，2D） |
| 属性 | `k`（必选）、`renorm`（默认 0）、`output_softmax_result_flag`（默认 false） | `active_num`、`expert_capacity`、`expert_num`、`drop_pad_mode`、`expert_tokens_count_or_cumsum_flag`、`expert_tokens_before_capacity_flag`，全部可选且默认 0 / false |
| 输出 | `y`（同 x dtype）、`expert_idx`（int32）、`softmax_result`（可选，float32） | `expanded_x`、`expanded_row_idx`（int32）、`expert_tokens_count_or_cumsum`（可选）、`expert_tokens_before_capacity`（可选） |
| 芯片 | Ascend 950PR/950DT、A3、A2（950 用独立的 `_apt` 入口 + `arch35/` 实现） | 同左，另有 310P 配置（`__CCE_AICORE__ == 200` 分支） |
| 核类型 | `KERNEL_TYPE_MIX_AIV_1_0`，纯向量核，Cube 核直接 `return` | 同左 |

来源：两个算子的 `README.md` 与 `op_host/*_def.cpp`。

### 1.2 数学定义

**门控算子**只有两个公式，由 `renorm` 切换（`moe/moe_gating_top_k_softmax_v2/README.md`）：

renorm = 0，先 softmax 再 topk：

$$ \mathrm{softmaxResult} = \mathrm{softmax}(x, \mathrm{axis}=-1) $$

$$ y, \mathrm{expertIdx} = \mathrm{topK}(\mathrm{softmaxResult}, k) $$

renorm = 1，先 topk 再对选出的 k 个做 softmax：

$$ \mathrm{topkOut}, \mathrm{expertIdx} = \mathrm{topK}(x, k) $$

$$ y = \mathrm{softmax}(\mathrm{topkOut}, \mathrm{axis}=-1) $$

两者的差别不只是顺序：renorm=0 时 y 是"全部 8 个专家上的概率中最大的 k 个"，一行 y 之和**小于 1**；renorm=1 时 y 是"被选中专家之间的归一化权重"，一行 y 之和**等于 1**。另外若某行 `finished[i] = true`（decode 结束的 slot），该行的 `expert_idx` 直接填 `num_experts`（即 x 最后一维的大小），下游据此丢弃。

**路由算子**是 5 步（`moe/moe_init_routing_v2/README.md`），记 `numRows` 为 token 数、`expertIdx` 展平后长度为 `numRows × k`：

$$ \mathrm{sortedExpertIdx}, \mathrm{sortedRowIdx} = \mathrm{keyValueSort}(\mathrm{expertIdx}) $$

$$ \mathrm{expandedRowIdxOut}[\mathrm{sortedRowIdx}[i]] = i $$

$$ \mathrm{expandedXOut}[i] = x[\mathrm{sortedRowIdx}[i] \bmod numRows] $$

$$ \mathrm{expertTokensCountOrCumsumOut}[i] = \mathrm{Cumsum}(\mathrm{Histogram}(\mathrm{sortedExpertIdx})) $$

$$ \mathrm{expertTokensBeforeCapacityOut}[i] = \mathrm{Histogram}(\mathrm{sortedExpertIdx}) $$

用一个小例子把两步串起来手算一遍。取 numRows=2、E=4、k=2，门控输入 x 的两行分别是 `[1.0, 2.0, 3.0, 0.5]` 和 `[0.0, 1.0, 0.0, 2.0]`：

| 步骤 | token 0 | token 1 |
|---|---|---|
| softmax（全部 4 个专家） | exp = [2.718, 7.389, 20.09, 1.649]，和 31.84 → **[0.085, 0.232, 0.631, 0.052]** | exp = [1, 2.718, 1, 7.389]，和 12.11 → **[0.083, 0.224, 0.083, 0.610]** |
| top-2（renorm=0） | expert_idx = **[2, 1]**，y = **[0.631, 0.232]**（和 0.863） | expert_idx = **[3, 1]**，y = **[0.610, 0.224]**（和 0.834） |
| 若 renorm=1 | top-2 原始值 [3.0, 2.0] → softmax → y = **[0.731, 0.269]** | [2.0, 1.0] → **[0.731, 0.269]** |

接着把 `expert_idx` 送进路由算子。展平成 `[2, 1, 3, 1]`（token 0 的两个 slot 在前）：

| 步骤 | 结果 | 说明 |
|---|---|---|
| keyValueSort | sortedExpertIdx = **[1, 1, 2, 3]**，sortedRowIdx = **[1, 3, 0, 2]** | 按专家号升序；值是原 slot 的下标 |
| 位置映射 | expandedRowIdx = **[2, 0, 3, 1]** | `expandedRowIdx[1]=0, [3]=1, [0]=2, [2]=3` |
| 取 x | expandedX = **[x₀, x₁, x₀, x₁]** | sortedRowIdx mod 2 = [0, 1, 0, 1] |
| 直方图 / cumsum | count = **[0, 2, 1, 1]**，cumsum = **[0, 2, 3, 4]** | 专家 0 没分到 token |

<div style="display:flex;gap:4px;align-items:center;flex-wrap:wrap;margin:8px 0;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">slot 0 → 专家 2</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">slot 1 → 专家 1</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">slot 2 → 专家 3</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">slot 3 → 专家 1</span>
  <span style="padding:0 6px;">⇒ 排序后</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;border:2px solid #43a047;">slot 1</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;border:2px solid #43a047;">slot 3</span>
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;border:2px solid #43a047;">slot 0</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;border:2px solid #43a047;">slot 2</span>
</div>

也就是说 `expanded_x` 的第 0、1 行来自专家 1 的两个 token，第 2 行来自专家 2，第 3 行来自专家 3；后面 GroupedMatMul 用 cumsum `[0, 2, 3, 4]` 就知道每个专家该处理 `[cumsum[e], cumsum[e+1])` 这一段。

**模型配置如何映射到参数**（只写仓库文档能确认的部分）：Mixtral 一类"8 专家、top-2、softmax 门控"的配置，对应本算子 `x` 的最后一维 = 8（专家数）、`k = 2`、路由算子 `expert_num = 8`；门控若实现为"先 softmax 再选"，用 `renorm = 0`，若实现为"先选再在选中专家间归一化"，用 `renorm = 1`——具体某个模型采用哪一种，仓库文档没有说明，**待确认**。DeepSeek 系列常见的 sigmoid 门控和分组路由（`n_group` / `group_topk`）**不在 v2 算子里**：`moe_gating_top_k_softmax_v2` 的 README、def 和 kernel 中都没有 sigmoid 或分组相关的属性，sigmoid 激活出现在 `moe_gating_top_k` / `moe_fused_topk`，分组参数出现在 `moe_fused_topk` 的文档中（本篇不展开）。

<div style="border-left:4px solid #f57c00;background:#fff8e1;padding:8px 12px;margin:10px 0;">
<b>注意</b>：<code>moe_gating_top_k_softmax_v2</code> 只支持 softmax 一种激活、没有分组 top-k。面试里若被问到 DeepSeek 的 group-wise routing 在昇腾上怎么做，答案不是这个算子，而是 <code>moe_fused_topk</code>（其细节本文未读，待确认）。
</div>

### 1.3 贯穿全文的 shape 例子

后文所有 tiling、UB、循环次数都用这一组数字算。平台按 UT 里的 Ascend910B 配置：40 个向量核、UB 192 KB（`tests/ut/op_host/test_moe_gating_top_k_softmax_v2_tiling.cpp:33-36`）。

<div style="display:flex;gap:4px;align-items:center;flex-wrap:wrap;margin:8px 0;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">tokens = 1024</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">num_experts = 8</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">topk k = 2</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">hidden = 1024</span>
  <span style="background:#f3e5f5;padding:4px 8px;border-radius:4px;">门控 x 为 fp32，路由 x 为 bf16</span>
  <span style="background:#eceff1;padding:4px 8px;border-radius:4px;">40 核 / UB 192 KB</span>
</div>

| 张量 | shape | 字节 | 备注 |
|---|---|---|---|
| 门控输入 x | [1024, 8] fp32 | 1024 × 8 × 4 = **32 KB** | 门控网络的输出 logits |
| 门控输出 y / expert_idx | [1024, 2] | 各 8 KB | expert_idx 为 int32 |
| 门控可选输出 softmax_result | [1024, 8] fp32 | 32 KB | 仅 `output_softmax_result_flag = true` 时写出 |
| 路由输入 x | [1024, 1024] bf16 | 1024 × 1024 × 2 = **2 MB** | 真正的大张量 |
| 路由输入 expert_idx | [1024, 2] int32 | 8 KB | 就是上面门控的 expert_idx |
| expanded_x | [2048, 1024] bf16 | 2048 × 1024 × 2 = **4 MB** | 每个 token 复制 k=2 份 |
| expanded_row_idx | [2048] int32 | 8 KB | 长度 = tokens × k |
| expert_tokens_count_or_cumsum | [8] int32 | 32 B | 每专家一行；平均每专家 2048 / 8 = **256** 个 token |

## 2. 工程结构

### 2.1 目录结构（只列关键文件）

```text
moe/moe_gating_top_k_softmax_v2/
├── op_host/
│   ├── moe_gating_top_k_softmax_v2_def.cpp          # 算子定义；950 用 _apt 入口
│   ├── moe_gating_top_k_softmax_v2_tiling.h         # 4 套 TilingData + key 常量 + Base 类
│   ├── moe_gating_top_k_softmax_v2_tiling_base.cpp  # shape/attr 校验，row/col/k 归一化
│   ├── moe_gating_top_k_softmax_v2_tiling_perf.cpp  # Perf 模板（优先级 1000）
│   ├── moe_gating_top_k_softmax_v2_tiling_ek_fullload.cpp  # E、K 全加载模板（10000）
│   ├── moe_gating_top_k_softmax_v2_tiling_k_fullload.cpp   # K 全加载模板（20000）
│   └── moe_gating_top_k_softmax_v2_tiling_k_renorm.cpp     # K 全加载 + renorm 模板（20001）
├── op_kernel/
│   ├── moe_gating_top_k_softmax_v2.cpp              # 入口，按 36 个 key 分发
│   ├── moe_gating_top_k_softmax_v2_perf.h           # Perf kernel（本文精读）
│   ├── moe_gating_top_k_softmax_v2_ek_fullload.h    # 调用高阶 API SoftMax/TopK 的通用 kernel
│   └── arch35/…                                     # 950 专属实现
└── tests/ut/{op_host,op_kernel}/…

moe/moe_init_routing_v2/
├── op_host/moe_init_routing_v2_tiling.cpp           # 单一 tiling 类，5 个子 TilingData
├── op_kernel/
│   ├── moe_init_routing_v2.cpp                      # 入口：20000 / 1000x / 1001x 分发
│   ├── moe_v2_init_routing_fullload.h               # 全加载性能模板（本文精读）
│   ├── moe_v2_sort_one_core.h / moe_v2_sort_multi_core.h  # 通用模板：排序
│   ├── moe_v2_expert_token_out.h                   # 通用模板：每专家 token 统计
│   ├── moe_v2_src_to_dst_op.h                      # 通用模板：sortedRowIdx → expandedRowIdx
│   └── moe_v2_gather_out.h                         # 通用模板：写 expanded_x
└── docs/MoeInitRoutingV2算子设计介绍.md             # 设计文档
```

### 2.2 调用链路

```mermaid
flowchart TD
    subgraph HOST["Host 侧（CPU）"]
        T1["gating tiling: TilingRegistry 按优先级询问 Perf 1000 → EK 10000 → K 20000"]
        T2["routing tiling: IsFullLoad 判断 → key 20000 或 1000x"]
        K1["SetTilingKey + SetBlockDim + SaveToBuffer"]
    end
    subgraph DEV["Device 侧（AI Core 向量核）"]
        E1["moe_gating_top_k_softmax_v2 入口 TILING_KEY_IS 分发"]
        E2["moe_init_routing_v2 入口 TILING_KEY_IS 分发"]
        C1["MoeGatingTopKSoftmaxV2Perf.Init / Process"]
        C2["MoeV2FullLoad.Init / Process"]
    end
    U["用户 aclnnXxxGetWorkspaceSize"] --> T1
    U --> T2
    T1 --> K1
    T2 --> K1
    K1 --> E1
    K1 --> E2
    E1 -->|"key 103011"| C1
    E2 -->|"key 20000"| C2
```

两个算子都沿用第 01 篇讲的"入口只做分发、实现走 `Init() → Process()`"的写法。区别在 Host：gating 用 **Tiling 模板注册表**（`REGISTER_OPS_TILING_TEMPLATE` + 优先级，和 RoPE 一样），routing 只有一个 tiling 类，由类内部的 `GetTilingKey()` 直接决定路径。

### 2.3 Host 与 Device 的契约：TilingData + TilingKey

**gating 的 key 是一个六位十进制编码**（`moe_gating_top_k_softmax_v2_tiling.h:170-178`）：

```cpp
const int TOPK_SOFTMAX_TILING_KEY_BASE_ALL = 100000;
const int TOPK_SOFTMAX_TILING_KEY_BASE_SCENE = 1000;
const int TOPK_SOFTMAX_TILING_KEY_BASE_RENORM = 100;
const int TOPK_SOFTMAX_TILING_KEY_BASE_DTYPE = 10;
const int TOPK_SOFTMAX_TILING_KEY_BASE_HALF = 2;
const int TOPK_SOFTMAX_TILING_KEY_BASE_BF16 = 3;
const int TOPK_SOFTMAX_TILING_KEY_BASE_COL_SMALLER_THAN_8 = 1;
const int TOPK_SOFTMAX_TILING_KEY_BASE_COL_FROM_8_TO_64 = 2;
const int TOPK_SOFTMAX_TILING_KEY_BASE_COL_BIGGER_THAN_64 = 3;
```

| 位 | 含义 | 取值 |
|---|---|---|
| 万位 | 场景 | 1 = EK 全加载，2 = K 全加载，3 = Perf |
| 百位 | renorm | 0 / 1 |
| 十位 | dtype | 1 = fp32，2 = fp16，3 = bf16 |
| 个位 | 路径相关 | EK：双缓冲标志 0/1；Perf：`colNumKey`（1 = col ≤ 8，2 = 8 < col ≤ 64，3 = col > 64） |

所以 **103011 = Perf + renorm 0 + fp32 + col ≤ 8**，101031 = EK 全加载 + renorm 0 + bf16 + 双缓冲，102111 = K 全加载 + renorm 1 + fp32（实际走 `MoeGatingTopKSoftmaxV2Renorm` 类）。注意个位在 EK 与 Perf 两条路径上语义不同，这是读 key 时容易踩的坑。

**routing 的 key 是五位的"查表式"编码**（`moe_init_routing_v2_tiling.cpp:19-27`）：万位 1 = 功能模板、2 = 性能模板；十位 0 = dropless、1 = drop&pad；个位 1 = 单核排序、2 = 多核排序；千位 1 额外表示 950 上"直方图用 regbase 指令"的变体（11001 等）。于是 10001 = dropless + 单核排序，10012 = drop&pad + 多核排序，**20000 = 全加载性能模板**。

## 3. Host 侧：Tiling 设计

### 3.1 算子定义（def.cpp 节选）

gating 的定义很短，值得看的是三个属性的类型和默认值（`moe/moe_gating_top_k_softmax_v2/op_host/moe_gating_top_k_softmax_v2_def.cpp:50-65`）：

```cpp
this->Attr("k").AttrType(REQUIRED).Int();
this->Attr("renorm").AttrType(OPTIONAL).Int(0);
this->Attr("output_softmax_result_flag").AttrType(OPTIONAL).Bool(false);
OpAICoreConfig membaseCfg;
membaseCfg.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .ExtendCfgInfo("opFile.value", "moe_gating_top_k_softmax_v2");
this->AICore().AddConfig("ascend910b", membaseCfg);
this->AICore().AddConfig("ascend910_93", membaseCfg);
// ... ascend950 的 opFile.value 为 "moe_gating_top_k_softmax_v2_apt"
```

routing 的属性全部 OPTIONAL 且默认 0 / false（`moe/moe_init_routing_v2/op_host/moe_init_routing_v2_def.cpp:54-59`）：`active_num`、`expert_capacity`、`expert_num`、`drop_pad_mode`、`expert_tokens_count_or_cumsum_flag`、`expert_tokens_before_capacity_flag`。Tiling 会根据 `drop_pad_mode` 把互斥的开关强制清零：dropless 场景不输出 `expert_tokens_before_capacity`，drop&pad 场景不输出 `expert_tokens_count_or_cumsum`（`moe_init_routing_v2_tiling.cpp:246-252`）。

### 3.2 Tiling 模板划分表

**gating**：注册表是 `std::map<int32_t, TilingClassCase>`，按 key 升序遍历，第一个 `DoTiling()` 不返回 `GRAPH_PARAM_INVALID` 的类胜出（`common/include/tiling_base/tiling_templates_registry.h:97-125`）。

| 优先级 | tiling 类 | 触发条件（`IsCapable`） | 实现类 |
|---|---|---|---|
| 999 | `PerfRegbase` | 950 且 col ≤ 1024、col % 8 == 0、k ≤ 8（或 col < 8） | `arch35/moe_gating_top_k_softmax_v2_perf.h` |
| 1000 | `Perf` | 非 950 且 col ≤ 1024、col % 8 == 0、k ≤ 8（或 col < 8） | `MoeGatingTopKSoftmaxV2Perf` |
| 10000 | `EKFullLoad` | col ≤ 8160 且 UB 能装下一行 E 个专家 + k 个输出 | `MoeGatingTopKSoftmaxV2EKFullLoad` |
| 20000 | `KFullLoad` | renorm = 0，UB 能装下 k 个输出 | `MoeGatingTopKSoftmaxV2KFullLoad` |
| 20001 | `KRenorm` | renorm = 1，同上 | `MoeGatingTopKSoftmaxV2Renorm` |

`Perf::IsCapable` 的原文（`moe_gating_top_k_softmax_v2_tiling_perf.cpp:91-100`）：

```cpp
bool MoeGatingTopKSoftmaxV2PerfTiling::IsCapable()
{
    if (Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
        return false;
    }
    if ((col <= MAX_COL && col % CONSTANT_EIGHT == 0 && k <= CONSTANT_EIGHT) || (col < CONSTANT_EIGHT)) {
        return true;
    }
    return false;
}
```

为什么 Perf 要求 col 是 8 的倍数且 k ≤ 8？读完 §4.3 就明白：Perf kernel 用硬件 `Sort32` 对"补齐到 32 个元素的一行"排序，再用一个 32 位的 `GatherMask` 掩码同时挑出 k 个值和 k 个下标；k ≤ 8 时 2k 个位置才装得进一个掩码。

**routing**：只有一个 `MoeInitRoutingV2TilingBase`，由 `GetTilingKey()` 选路（`moe_init_routing_v2_tiling.cpp:388-413`）：

```cpp
uint64_t MoeInitRoutingV2TilingBase::GetTilingKey() const
{
    if (isFullLoad) {
        return TILING_KEY_HIGH_PERFORMANCE;          // 20000
    }
    context_->SetScheduleMode(1);
    bool histWithRegBase = regBase && expertNum <= HIST_REGBASE_MAX_EXPERT_NUM;
    if (dropPadMode == 0) {
        if (totalLength <= sortLoopMaxElement) { // 排序只用到一个核排序
            return histWithRegBase ? TILING_KEY_DROPLESS_HIST_REGBASE_SORT_ONE_CORE : TILING_KEY_DROPLESS_SORT_ONE_CORE;
        } else {
            return histWithRegBase ? TILING_KEY_DROPLESS_HIST_REGBASE_SORT_MULTI_CORE : TILING_KEY_DROPLESS_SORT_MULTI_CORE;
        }
    } // ... dropPadMode == 1 时对称地返回 10011 / 10012
    return tilingKey_;
}
```

| key | 条件 | kernel 流程 |
|---|---|---|
| 20000 | `IsFullLoad()`：totalLength ≤ 单核排序上限、cols ≤ 16376、dropless、UB 装得下 | `MoeV2FullLoad`：每核冗余排序，无多核同步 |
| 10001 / 10002 | dropless，按 totalLength 是否超过 `sortLoopMaxElement` 分单核 / 多核 | Sort → ExpertTokenOut → SrcToDst → GatherOut，每步之间 `SyncAll` |
| 10011 / 10012 | drop&pad，同上 | Sort → ExpertTokenOut → SrcToDstWithCapacity → GatherOut |
| 11001 … 11012 | 950 且 expertNum ≤ 256 | 直方图改用 regbase 指令的变体 |

### 3.3 用 §1.3 的 shape 算一遍 tiling

**gating（row = 1024，col = 8，k = 2，fp32，renorm = 0）**

1. 选路：col = 8 ≤ 1024，8 % 8 == 0，k = 2 ≤ 8，非 950 → **Perf**，key = 100000 + 3×1000 + 0 + 1×10 + colNumKey(8) = 100000 + 3000 + 10 + 1 = **103011**（renorm = 1 则为 103111）。
2. 对齐：`gatingAlignCol = CeilDiv(8, 32) × 32 = 32`（TopK 要求一行 32 个元素对齐）；`colBytesAlign = CeilDiv(8, 8) × 8 = 8`（softmax 只要求 32 字节对齐，8 个 fp32 正好 32 B）；`kAlign = CeilDiv(2, 8) × 8 = 8`。
3. 每核行数：`calcMaxRowInUb` 从 `blockRow = CeilDiv(1024, 40) = 26` 开始试，`isBufferSizeEnough(26, …)` 需要 96 + 2×32 + 26×32×4×(6 + 1) = 26784 B ≤ 192 KB → 一次就够，**maxRow = 26**，`bufferElemSize = max(26 × 32, 64) = 832`。
4. 核切分（`moe_gating_top_k_softmax_v2_tiling_perf.cpp:116-118`）：`blockFormer = 26`，`blockNum = CeilDiv(1024, 26) = 40`，`blockTail = 1024 − 39 × 26 = 10`。前 39 个核各 26 行，最后一个核 10 行；`ubLoopOfFormerBlock = CeilDiv(26, 26) = 1`，即每个核一次 UB 循环就处理完。
5. 掩码：`topKValuesMask = GenValuesMask(2) = 0b0101`，`topKIndicesMask = GenIndicesMask(2) = 0b1010`。

<div style="display:flex;gap:3px;align-items:center;flex-wrap:wrap;margin:8px 0;font-size:90%;">
  <span style="background:#e8f5e9;padding:3px 6px;border-radius:3px;">核 0：26 行</span>
  <span style="background:#e8f5e9;padding:3px 6px;border-radius:3px;">核 1：26 行</span>
  <span style="background:#f1f8e9;padding:3px 6px;border-radius:3px;">…</span>
  <span style="background:#e8f5e9;padding:3px 6px;border-radius:3px;">核 38：26 行</span>
  <span style="background:#fff3e0;padding:3px 6px;border-radius:3px;">核 39：10 行（tail）</span>
  <span style="padding:0 6px;">共 40 核，每核 1 次 UB 循环</span>
</div>

| 字段 | 值 | 算式 |
|---|---|---|
| `row` / `col` / `k` | 1024 / 8 / 2 | — |
| `colAlign` / `colBytesAlign` / `kAlign` | 32 / 8 / 8 | 见上 |
| `blockNum` / `blockFormer` / `blockTail` | 40 / 26 / 10 | CeilDiv(1024, 40) |
| `ubFormer` / `ubTailOfFormerBlock` / `ubTailOfTailBlock` | 26 / 26 / 10 | 一次装下 |
| `bufferElemSize` | 832 | 26 × 32 |
| `topKValuesMask` / `topKIndicesMask` | 5 / 10 | 0b0101 / 0b1010 |

**routing（n = 1024，k = 2，cols = 1024，expertNum = 8，dropless，bf16）**

1. `totalLength = n × k = 2048`；`activateNum = min(2048, active_num=2048) = 2048`（`active_num` 传 0 时取全长）。
2. 单核排序上限：`sortLoopMaxElement = 196608 / (4 × 2 × 4) / 32 × 32 = 6144`（一个排序元素要 value + index 两份 int32，再乘 4 份工作区，见 §3.3 常量 `NUM_TWO * NUM_FOUR`）。
3. `IsFullLoad()`（`moe_init_routing_v2_tiling.cpp:694-715`）：2048 ≤ 6144 ✓，1024 ≤ 16376 ✓，dropless ✓；再算 UB：sortSpace = 2048 × 4 × 6 = 49152，otherSpace = 2048 × 4 × 3 = 24576，expertSpace = 32，每核 x 行数 = ⌊1024 / 40⌋ + 2 = 27（余数 24 > 1 故加 2），gatherSpace = 2048 B × 27 = 55296；剩余 196608 − 49152 − 24576 − 32 − 55296 = **67552 B > 0** → **全加载，key = 20000**。
4. 子 tiling：`vbsComputeParamsOp.needCoreNum = 1`（排序本身一个核就够）；`vmsMiddleComputeParamsOp.needCoreNum = 0`（无需中间归并）；`sortOutComputeParamsOp.oneLoopMaxElements = 2040`；`gatherOutComputeParamsOp`：`needCoreNum = 40`，`perCoreRows = CeilDiv(2048, 40) = 52`，`lastCoreRows = 2048 − 39 × 52 = 20`，`perCorePerLoopRows = 52`，`perLoopCols = 1024`，`colLoops = 1`。

### 3.4 workspace 大小

gating 只申请系统 workspace：`SYSTEM_WORKSPACE = 16 MB`（`moe_gating_top_k_softmax_v2_tiling_perf.cpp:155-159`），UT 断言 16777216。

routing 除 16 MB 外还要三块（`moe_init_routing_v2_tiling.cpp:415-433`）：

```cpp
size_t expertTokenFlagSize = static_cast<size_t>(aivNum) * 2U * sizeof(int32_t);
size_t scatterWorkspaceSize = static_cast<size_t>(totalLength * sizeof(int32_t) * NUM_TWO);
sortWorkspaceSize =
    is310P ? static_cast<size_t>(totalLength * sizeof(float) * REGIONP_ROPOSAL_SIZE * NUM_THREE + SYNC_WORKSPACE) :
             static_cast<size_t>(totalLength * sizeof(float) * NUM_TWO * NUM_THREE);
```

代入：排序工作区 2048 × 4 × 2 × 3 = 49152 B，散射工作区 2048 × 4 × 2 = 16384 B，核同步标志 40 × 2 × 4 = 320 B，合计 16777216 + 65856 = **16843072 B ≈ 16.06 MB**。即使走 20000 不用这些中间区，tiling 仍按通用模板申请——workspace 多申请不浪费多少，少申请会出错。

## 4. Device 侧：Kernel 设计

### 4.1 kernel 入口与按 key 分发

gating 入口是一棵 36 个分支的 if 树（`moe/moe_gating_top_k_softmax_v2/op_kernel/moe_gating_top_k_softmax_v2.cpp:59-72, 122-124`）：

```cpp
extern "C" __global__ __aicore__ void moe_gating_top_k_softmax_v2(
    GM_ADDR gating, GM_ADDR finished, GM_ADDR out, GM_ADDR indicesOut, GM_ADDR softmaxOut, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (g_coreType == AIC) {
        return;
    }
    if (TILING_KEY_IS(101010)) {
        MOE_GATING_TOP_K_SOFTMAX_V2_EK_FULL_LOAD_IMPL(float, 1, 0);   // <dtype, 缓冲数, renorm>
        return;
    } // ...
    else if (TILING_KEY_IS(103011)) {
        MOE_GATING_TOP_K_SOFTMAX_V2_PERF_IMPL(float, 0, ColRangeEnum::SMALLER_THAN_8);
        return;
    } // ...
}
```

宏 `MOE_GATING_TOP_K_SOFTMAX_V2_PERF_IMPL` 展开后是 `GET_TILING_DATA_WITH_STRUCT` + `MoeGatingTopKSoftmaxV2Perf<INPUT_TYPE, RENORM, COL_RANGE>` 的 `Init/Process`。三个模板参数把 dtype、renorm、col 范围变成 `if constexpr`，同一段源码为不同 key 编译出不同的指令序列——这是第 01 篇讲的"`TILING_KEY_IS` 按键独立编译"在 MoE 里的用法。

routing 入口对 950（`__NPU_ARCH__ == 3510`）、310P（`__CCE_AICORE__ == 200`）和其余平台分别写了三段，A2/A3 走最后一段（`moe/moe_init_routing_v2/op_kernel/moe_init_routing_v2.cpp:188-195`）：

```cpp
if (TILING_KEY_IS(20000)) {
    TPipe sortPipe;
    MoeV2FullLoad<DTYPE_X> op;
    op.Init(x, expertIdx, expandedX, expandedRowIdx, expertTokensCountOrCumsum, userWS, t, &sortPipe);
    op.Process();
    sortPipe.Destroy();
    return;
}
// 以下是 10001/10011 → MoeV2SortOneCore，10002/10012 → MoeV2SortMultiCore，
// 再接 MoeV2ExpertTokenOut / MoeV2SrcToDstOp / MoeV2GatherOut 的通用流程
```

### 4.2 数据流

gating 的 Perf kernel，以 renorm = 0、fp32 为例：

```mermaid
flowchart LR
    subgraph CORE["每个向量核（本核 26 行）"]
        GM["GM gating 26×8 fp32 = 832 B"]
        Q1["gatingQueue 双缓冲"]
        SM["SoftmaxFP32Perf: ReduceMax → Sub → Exp → ReduceSum → Div"]
        SO["softmaxResultOutQueue 26×8 fp32"]
        RR["Rearrange 8 → 32 元素对齐"]
        PD["DuplicatePad 补 -inf 到 32 个"]
        IX["InitIndex 0..31"]
        S32["Sort32 26 次 repeat"]
        GMK["GatherMask 掩码 0101 / 1010 取 top-2 值与下标"]
        TQ["topKOutsQueue 值 26×2 + 下标 26×2"]
        OUT["GM y / expert_idx 各 208 B"]
        GM -->|"CopyIn DataCopyPad"| Q1
        Q1 --> SM --> SO
        SO -->|"softmaxFlag=1 时 CopyOutSoftmax 832 B"| GM2["GM softmax_result"]
        SO --> RR --> PD --> IX --> S32 --> GMK --> TQ
        TQ -->|"CopyOutPhase0"| OUT
    end
```

routing 的全加载 kernel：

```mermaid
flowchart TD
    subgraph ALL["40 个核各自冗余执行（blockIdx 小于 40）"]
        CI["CopyIn: expert_idx 2048×int32 + ArithProgression 0..2047"]
        NEG1["Cast fp32 → 乘 -1"]
        S1["Sort 64 次 repeat（每 32 个元素一次）"]
        EX1["Extract → sortedExpertIdx, sortedRowIdx"]
        NEG2["sortedRowIdx 乘 -1，值改为 0..2047"]
        S2["再 Sort 一次"]
        EX2["Extract → expandedRowIdx = [2, 0, 3, 1] 这种"]
    end
    C0["仅核 0：CopyOutIdx 写 expanded_row_idx 8 KB"]
    C39["仅核 39：标量循环统计每专家 token 数 → cumsum [8]"]
    CX["每核 CopyOutX：读 x 的 26 行，按 expandedRowIdx 写出 52 行"]
    CI --> NEG1 --> S1 --> EX1 --> NEG2 --> S2 --> EX2
    EX2 --> C0
    EX1 --> C39
    EX2 --> CX
```

两张图放在一起能看出两种截然不同的并行哲学：gating 的 40 个核**各管一段互不相干的行**，没有同步；routing 的排序结果是全局的（第 i 行该去哪取决于所有 token 的专家号），通用模板只能"一个核排序 → 同步 → 所有核读结果"，而全加载模板干脆让**每个核都把 2048 个元素排一遍**，省掉同步。

### 4.3 核心计算步骤

#### 4.3.1 gating：四步 softmax，全程 fp32

`SoftmaxFP32Perf`（`moe_gating_top_k_softmax_v2_perf.h:364-375`）：

```cpp
__aicore__ inline void SoftmaxFP32Perf(
    const LocalTensor<float>& dst, const LocalTensor<float>& src, const LocalTensor<float>& tmpBuffer0,
    const LocalTensor<float>& tmpBuffer1, const int32_t curRowsNum, const uint32_t colBytesAlign,
    const uint32_t col)
{
    ReduceMaxFP32Perf(tmpBuffer0, src, tmpBuffer1, curRowsNum, colBytesAlign, col);
    SubInlineBrcFP32Perf(dst, src, tmpBuffer0, tmpBuffer1, curRowsNum, colBytesAlign);
    Exp(dst, dst, curRowsNum * colBytesAlign);
    PipeBarrier<PIPE_V>();
    ReduceSumFP32Perf(tmpBuffer0, dst, tmpBuffer1, curRowsNum, colBytesAlign, col);
    DivInlineBrcFP32Perf(dst, dst, tmpBuffer0, tmpBuffer1, curRowsNum, colBytesAlign);
}
```

就是标准的"减最大值 → exp → 除以和"。两个细节：`Brcb` 把每行一个标量（最大值 / 和）广播成 8 个，再按行做 `Sub` / `Div`；`DuplicatePadValue` 在做 `ReduceMax` 之前把补齐位置填 `-inf`、做 `ReduceSum` 之前填 0，这样 padding 不参与归约。对 §1.3 的 col = 8，走的是 `colRange == SMALLER_THAN_8` 分支：一行 8 个 fp32 正好 32 字节 = 1 个 block，一条带 counter 掩码的 `BlockReduceMaxIntrinsicsImpl`（掩码 26 × 8 = 208 个元素）就把 26 行的最大值一次算完。fp16 / bf16 输入先 `Cast` 成 fp32 再进这个函数（`ComputePhase1` 的 `else` 分支），最后用 `CAST_RINT` 转回原类型。

#### 4.3.2 gating：TopK 在 NPU 上怎么做——排序 + 掩码抽取

`TopKFP32Perf`（`moe_gating_top_k_softmax_v2_perf.h:639-662`）：

```cpp
__aicore__ inline void TopKFP32Perf(
    const LocalTensor<float>& dstValues, const LocalTensor<int32_t>& dstIndices, const LocalTensor<float>& src,
    const LocalTensor<uint32_t>& pattern, const LocalTensor<float>& tmpBuffer, const int32_t curRowsNum,
    const MoeGatingTopKSoftmaxV2PerfTilingData* __restrict tilingData)
{
    if (tilingData->k == 1 && tilingData->colBytesAlign <= REDUCE_MAX_SIZE) {
        WholeReduceMax(
            tmpBuffer, src, tilingData->colBytesAlign, curRowsNum, BLOCK_BYTES, 1,
            tilingData->colBytesAlign / CONSTANT_EIGHT, ReduceOrder::ORDER_VALUE_INDEX);
        PipeBarrier<PIPE_V>();
    } else {
        Rearrange(dstValues, src, curRowsNum, tilingData);       // 32 字节对齐 → 32 元素对齐
        DuplicatePad(dstValues, curRowsNum, tilingData);         // 补 -inf
        InitIndex(dstIndices, curRowsNum, tilingData);           // 0, 1, ..., 31
        SortFP32Perf(tmpBuffer, dstValues, dstIndices, curRowsNum, tilingData);
        if (tilingData->colAlign > SORT_UNIT) {
            MergeSortFP32Perf(tmpBuffer, tmpBuffer, dstValues, curRowsNum, tilingData);
        }
    }
    ExtractKFP32Perf(dstValues, dstIndices, tmpBuffer.ReinterpretCast<int32_t>(), pattern, curRowsNum, tilingData);
    if (exitFinished) {
        UpdateIndices(dstIndices, tmpBuffer.ReinterpretCast<int32_t>(), pattern, curRowsNum, tilingData);
    }
}
```

把它拆开看：

1. **k = 1 且 col ≤ 64 时根本不排序**：`WholeReduceMax(…, ORDER_VALUE_INDEX)` 一条指令同时返回最大值和它的下标。
2. **否则排序**。`SortFP32Perf` 调用硬件指令 `Sort32(dst, src0, src1, colAlign × curRowsNum / 32)`，每次 repeat 对 32 个 (key, index) 对排序。对本例 colAlign = 32，一行正好一个 repeat，共 26 次。
3. **col > 32 时多路归并**：`MergeSortFP32Perf` 先把每 32 个的排序结果用 `MrgSort` 四路归并（`MERGE_LIST_MAX_NUM = 4`），最多支持 128 个专家；超过 128 再分段归并、最后两路合一。这就是 Perf 要求 col ≤ 1024 的来源。
4. **用掩码抽取 top-k**：`ExtractKFP32Perf` 对排好的结果做两次 `GatherMask`，一次用 `topKValuesMask`，一次用 `topKIndicesMask`。掩码由 Host 端生成（`moe_gating_top_k_softmax_v2_tiling_perf.cpp:42-58`）：

```cpp
static uint32_t GenIndicesMask(int64_t k)
{
    uint32_t mask = TWO; // 10
    for (int i = 1; i < k; ++i) {
        mask = (mask << TWO) | TWO;
    }
    return mask;
}
static uint32_t GenValuesMask(int64_t k)
{
    uint32_t mask = 1; // 01
    for (int i = 1; i < k; ++i) {
        mask = (mask << TWO) | 1;
    }
    return mask;
}
```

k = 2 时值掩码是 `0b0101`、下标掩码是 `0b1010`——奇偶位各取一半。这说明 `Sort32` 的输出布局是 **(key₀, idx₀, key₁, idx₁, …) 交错**的 64 个元素，`GatherMask` 的 64 位掩码（两个 uint32）从中一次性挑出 k 个值和 k 个下标并压紧。代码注释写明了 k ≤ 8 的原因："only k <= 8 is supported in this class, so one uint32 number is enough to do GatherMask"。

5. **finished 处理**：`UpdateIndices` 把 finished 标志转成 int32、乘 col、广播到 k 份，再与下标取 `Max`——下标总小于 col，所以 finished 行的下标被"顶"成 col，即 num_experts。

#### 4.3.3 routing：两次排序，取负把降序变升序

`SortCompute`（`moe_v2_init_routing_fullload.h:92-131`，有删节）：

```cpp
LocalTensor<int32_t> inLocal = sortDataCopyInQueue.DeQue<int32_t>();
LocalTensor<int32_t> expertIdxLocal = inLocal[0];
LocalTensor<float> expertIdxLocalFp32 = expertIdxLocal.ReinterpretCast<float>();
Cast(expertIdxLocalFp32, expertIdxLocal, RoundMode::CAST_ROUND, this->totalLength);
PipeBarrier<PIPE_V>();
Muls(expertIdxLocalFp32, expertIdxLocalFp32, (float)-1, this->totalLength);     // 取负
// ... 尾部不足 32 个的部分用 MIN_FP32 补齐 ...
ArithProgression<int32_t>(inLocal[this->sortNum_], 0, 1, this->totalLength);    // 值 = 0..N-1
LocalTensor<float> sortedLocal = sortedBuffer.Get<float>(GetSortLen<float>(this->sortNum_));
Sort<float, true>(sortedLocal, concatLocal, rowIdxLocal, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);
PipeBarrier<PIPE_V>();
LocalTensor<float> expandedExpertIdxLocal = expandedExpertIdxCopyOutQueue_.AllocTensor<float>();
LocalTensor<uint32_t> expandDstToSrcRowLocal = expandDstToSrcRowQueue_.AllocTensor<uint32_t>();
Extract(expandedExpertIdxLocal, expandDstToSrcRowLocal, sortedLocal, this->sortNum_ / ONE_REPEAT_SORT_NUM);
PipeBarrier<PIPE_V>();
// ... 取回正的专家号：expandedExpertIdxLocal 乘 -1 再 Cast 回 int32 ...
```

这段里有三个值得记住的技巧：

- **取负**：`Sort<float, true>` 的输出按 key **降序**排（从两次取负和 gating 里 `-inf` 补在尾部可以反推），先对专家号乘 −1，降序排 −x 就等于升序排 x，专家 0 的 token 自然排在最前。
- **int32 当 float 排**：专家号和行号都是非负整数，`Cast` 到 fp32 后比较大小与整数比较一致（totalLength ≤ 6144 远小于 fp32 的 2²⁴ 精确整数范围），这样能复用 fp32 的排序指令。
- **排序即位置映射**：第二次排序把第一次得到的 `sortedRowIdx` 取负后作 key、用 `0..N−1` 作值，降序排完再 `Extract`，得到的值序列正好是 `expandedRowIdx`——一次排序代替了 N 次"按位置散写"。拿 §1.2 的例子验证：sortedRowIdx = [1, 3, 0, 2]，取负 [−1, −3, 0, −2] 降序 → [0, −1, −2, −3]，对应的值 [2, 0, 3, 1]，与手算一致。

`sortNum_ / ONE_REPEAT_SORT_NUM` = 2048 / 32 = 64 次 repeat，每次排 32 对。通用模板里 `MoeV2SortOneCore` / `MoeV2SortMultiCore` 做的是同样的排序，只是超过 6144 个元素时先按核切分、各核排完再由一个核用 `MrgSort` 归并（`moe_v2_mrgsort.h`），而且结果写到 workspace 供所有核读取。

#### 4.3.4 routing：每专家 token 数怎么统计

README 写的是"直方图再 cumsum"，kernel 里并没有显式的直方图指令，而是利用**排好序后相同专家号连续**这一事实，用一个标量循环做游程统计（`moe_v2_init_routing_fullload.h:204-231`）：

```cpp
int32_t lastExpertId = expandedExpertIdx.GetValue(0);
int64_t tokenCount = 0;
for (int64_t i = 0; i < this->totalLength; i++) {
    int32_t curExpertId = expandedExpertIdx.GetValue(i);
    tokenCount++;
    while (lastExpertId < curExpertId) {
        expertTokensCount.SetValue(lastExpertId, tokenCount - 1);
        if (this->expertTokensCountOrCumsumFlag == EXERPT_TOKENS_COUNT) {
            tokenCount = 1;                       // 要 count：每换一个专家就重新计数
        }
        lastExpertId++;
    }
}
expertTokensCount.SetValue(lastExpertId, tokenCount);
if (this->expertTokensCountOrCumsumFlag == EXERPT_TOKENS_CUMSUM) {
    lastExpertId++;
    while (lastExpertId < this->expertNum) {     // 要 cumsum：后面的专家沿用累计值
        expertTokensCount.SetValue(lastExpertId, tokenCount);
        lastExpertId++;
    }
}
```

循环走一遍 2048 个元素，`tokenCount` 一直是累计值：遇到专家号跳变就把当前累计值写给上一个专家，这就是 cumsum；若 flag 要求 count，就在跳变时把计数器重置为 1。没有 token 的专家（如 §1.2 的专家 0）靠 `while (lastExpertId < curExpertId)` 补 0。`GetValue / SetValue` 是逐元素的标量访问，2048 次循环在向量核上很慢，但排序本身才是瓶颈，这一步只在最后一个排序核上做一次。

#### 4.3.5 routing：scatter 写出 expanded_x

`CopyOutX`（`moe_v2_init_routing_fullload.h:245-284`，有删节）：

```cpp
int64_t curRowsStart = this->blockIdx_ * this->perCoreRows_;
int64_t startXRow = curRowsStart / this->k_;
int64_t endXRow = (curRowsStart + this->coreRows_ - 1) / this->k_;
DataCopyPad(xLocal, xGm_[startXRow * this->cols_], dataXCopyParams, dataXCopyPadParams);   // 一次搬入本核要用的 x 行
SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
int64_t k = 0;
for (int64_t i = startXRow; i <= endXRow; i++) {                     // 按 x 的行（token）遍历
    for (; k < this->perCoreRows_ && curRowsStart / this->k_ == i; curRowsStart++, k++) {
        int32_t outIndex = expandedRowIdx.GetValue(curRowsStart);     // 这个 slot 在 expanded_x 里的目标行
        if (outIndex < this->activateRows_) {
            DataCopyPad(expandedXGm_[outIndex * this->cols_], xLocal[(i - startXRow) * inFactor], intriParams);
        }
    }
}
```

这是**散射（Scatter）**而不是聚合：按源 slot 的顺序遍历，每个 token 的 x 行只从 GM 读一次，再写到 `expanded_row_idx` 指定的目标行。读是顺序的、写是随机的，但每次写都是一整行 2 KB 的连续块，对 HBM 依然友好。通用模板的 `MoeV2GatherOut::CopyOut`（`moe_v2_gather_out.h:87-137`）逻辑相同，只是下标来自 workspace 且多了 drop&pad 时 `outIndex == -1` 跳过的判断。

### 4.4 用 §1.3 的 shape 走一遍单个核

**gating 的核 0（Perf，key 103011）**：

| 步骤 | 数据量 | 指令 / 次数 |
|---|---|---|
| `CopyIn` | gating 26 行 × 8 × 4 B = **832 B**（`colBytesAlign == col`，一条 `DataCopyPad` 搬 1 块） | 1 次 MTE2 |
| `SoftmaxFP32Perf` | 26 × 8 = 208 个 fp32 | BlockReduceMax 1 条（counter 掩码 208）、Sub / Exp / BlockReduceSum / Div 各 1 条 |
| `CopyOutSoftmax`（flag = true） | 26 × 8 × 4 = **832 B** | 1 次 MTE3 |
| `Rearrange` + `DuplicatePad` + `InitIndex` | 26 行 × 32 元素 | DataCopy 1 条、Duplicate 1 条、ArithProgression + Copy 若干 |
| `Sort32` | 26 × 32 对 | **26 次 repeat** |
| `GatherMask` × 2 | 每行取 2 个 | 各 26 次 repeat |
| `CopyOutPhase0` | expert_idx 26 × 2 × 4 = **208 B**，y **208 B** | 2 次 MTE3 |

核 39 只处理 10 行，各步骤同理乘以 10 / 26。40 个核合计读 32 KB、写 8 KB + 8 KB + 32 KB，整个算子的数据量还不到一次 L2 缓存的大小——门控算子的耗时几乎全是指发射和同步开销，这也是为什么 Perf 模板要尽量减少指令条数。

**routing 的核 0（全加载，key 20000）**：

| 步骤 | 数据量 | 说明 |
|---|---|---|
| `CopyIn` | expert_idx 2048 × 4 = **8 KB** + 生成 0..2047 | 每个核都搬一份 |
| 第一次 `Sort` | 2048 对 | **64 次 repeat** |
| 第二次 `Sort` | 2048 对 | 64 次 repeat |
| `CopyOutIdx` | expanded_row_idx 8 KB | 只有核 0 写 |
| `ComputeExpertTokenCountOrCumsum` | 2048 次标量读 + 8 次写 | 只有核 39 做 |
| `CopyOutX` | 读 x 第 0–25 行 = 26 × 2 KB = **52 KB**；写 expanded_x 第 0–51 行 = 52 × 2 KB = **104 KB** | 每核一次搬入 x，52 次 `DataCopyPad` 写出 |

40 个核合计读 x 2 MB（每行恰被一个核读一次）、写 expanded_x 4 MB；核 39 只处理 20 个 slot，读 10 行 x、写 20 行。排序部分每个核重复做了 2048 元素的两次排序，总计算量是通用模板的 40 倍，但省掉了 3 次全核 `SyncAll`——在 2048 这种规模下，排序本身只有 128 次 repeat，同步才是大头。

### 4.5 内存管理与 UB 容量验证

**gating Perf kernel 的 UB 分配**（`moe_gating_top_k_softmax_v2_perf.h:80-89`，`bufferElemSize = 832`，fp32）：

| 缓冲区 | 份数 | 每份 | 字节 |
|---|---|---|---|
| `gatingQueue`（输入，双缓冲） | 2 | 832 × 4 | 6656 |
| `finishedQueue`（有 finished 时） | 2 | ⌈26 × 1 / 32⌉ × 32 = 32 | 64 |
| `topKOutsQueue`（值 + 下标） | 1 | 832 × 4 × 2 | 6656 |
| `patternTensor`（3 个掩码） | 1 | 96 | 96 |
| `tmpTensor`（排序 / 归约临时） | 1 | 832 × 4 × 2 | 6656 |
| `softmaxResultOutQueue` | 1 | 832 × 4 | 3328 |
| **合计** | | | **23456 B ≈ 22.9 KB ≤ 192 KB** |

**routing 全加载 kernel 的 UB 分配**（`moe_v2_init_routing_fullload.h:335-355`，`buffSize = sortNum_ × 4 = 8192`，bf16）：

| 缓冲区 | 字节 | 算式 |
|---|---|---|
| `xCopyInQueue_` | 53248 | AlignBytes(1024, 2) × 26 行 |
| `expandedRowIdxCopyOutQueue_` / `expandedExpertIdxCopyOutQueue_` / `expandDstToSrcRowQueue_` | 8192 × 3 | 2048 × 4 |
| `expertTokensCopyOutQueue_` | 32 | AlignBytes(8, 4) |
| `sortDataCopyInQueue_`（key + value） | 16384 | 8192 × 2 |
| `tempBuffer` / `sortedBuffer` | 16384 × 2 | 8192 × 2 |
| **合计** | **127008 B = 124 KB ≤ 192 KB** | |

Host 端 `IsFullLoad()` 里的预算（§3.3）比 kernel 实际分配保守一些——它按 6 份排序缓冲计算，而 kernel 实际是 key/value 2 份 + temp + sorted 共 4 份，加上 x 的行数按 27 而非 26 估。这种"host 多估一点、device 不越界"的余量是写 tiling 时的常规做法。

## 5. 性能设计

**gating**：

- **软件流水**：`Process()` 先 `CopyIn(0)`，然后循环体是"算第 i 块 → 搬第 i + 1 块 → 写第 i 块"，配合 `gatingQueue` 的双缓冲，让 MTE2 搬运与向量计算重叠（`moe_gating_top_k_softmax_v2_perf.h:92-108`）。本例只有 1 次循环，流水退化为"预取 → 算 → 写"，但 tokens 更多、每核需要多次 UB 循环时就能体现。
- **按 col 范围选归约指令**：col ≤ 8 用一条 `BlockReduceMax`（一行正好一个 block），8 < col ≤ 64 用 `WholeReduceMax`，col > 64 先按 64 个元素分段再用 `Max` 归并——三种 `colRange` 都由 `if constexpr` 在编译期选定。
- **k = 1 免排序**：`WholeReduceMax(ORDER_VALUE_INDEX)` 直接拿到 argmax。
- **掩码代替逐元素挑选**：`GatherMask` 一条指令完成 top-k 的抽取与压紧，不需要标量循环。

**routing**：

- **冗余计算换同步**：通用模板 Sort → ExpertTokenOut → SrcToDst → GatherOut 四步之间各要一次 `SyncAll`（`moe_v2_sort_one_core.h:219-221`），因为每步都要占用整块 UB、必须等上一步写回 workspace。全加载模板让 40 个核各自把 2048 个元素排两遍，之后各核直接用自己 UB 里的 `expandedRowIdx` 做 scatter，**一次同步都不需要**。设计文档把这个取舍写得很清楚："在算子输入 shape 较小的场景，操作间的多核同步时间占比较高，成为性能瓶颈"。
- **scatter 而非 gather**：按源 token 顺序读 x，每个 token 行只读一次；若反过来按 expanded_x 的行去 gather，x 的同一行会被不同专家重复读取。
- **int32 复用 fp32 排序**：避免为整数单独写一套比较逻辑。
- **多核排序时归并树取 4 的幂**：`Tiling4VBSMultiCoreCompute` 把参与排序的核数向上取到 4^x（`moe_init_routing_v2_tiling.cpp:463-467`），这样中间归并（`Tiling4VMSMiddleCompute`）能用满四路 `MrgSort`。

## 6. 调用与测试

两个算子都是 aclnn 两段式接口。gating 的第一段（`docs/aclnnMoeGatingTopKSoftmaxV2.md`）：

```cpp
aclnnStatus aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize(
    const aclTensor *x, const aclTensor *finishedOptional, int64_t k, int64_t renorm,
    bool outputSoftmaxResultFlag, const aclTensor *yOut, const aclTensor *expertIdxOut,
    const aclTensor *softmaxResultOutOptional, uint64_t *workspaceSize, aclOpExecutor **executor);
```

routing 的第一段多出六个属性（`op_host/op_api/aclnn_moe_init_routing_v2.h`），示例程序 `examples/test_aclnn_moe_init_routing_v2.cpp` 的调用顺序与第 01 篇一致：初始化 → 建 aclTensor → `GetWorkspaceSize` → 按 `workspaceSize` 申请显存 → 执行 → 同步 → 拷回。

UT 的组织：

| 目录 | 文件 | 测什么 |
|---|---|---|
| `moe_gating_top_k_softmax_v2/tests/ut/op_host/` | `test_moe_gating_top_k_softmax_v2_tiling.cpp` | 用 `TilingContextPara` 构造 shape / dtype / 属性，断言 key、block dim、workspace。例如 `[1, 256, 16]` bf16、k = 16 → 101031（k > 8 所以走 EK 全加载）；同 shape 加 `renorm = 1` → 101111 |
| `moe_gating_top_k_softmax_v2/tests/ut/op_kernel/` | `test_moe_gating_top_k_softmax_v2.cpp` | 用 `ICPU_SET_TILING_KEY` 指定 key、手工填 TilingData，在 Simulator 或真机上跑 kernel 与 golden 比对 |
| `moe_init_routing_v2/tests/ut/op_host/` | `test_moe_init_routing_v2_tiling.cpp` | `RunMoeInitRoutingV2Case(N, H, K, activeNum, C, E, dropPadMode, countFlag, …)` 参数化构造用例，断言整串 TilingData。例如 N = 8、H = 30、K = 6、dropless → 20000；同参数 drop&pad → 10011 |
| `moe_init_routing_v2/tests/ut/op_kernel/` | `test_moe_init_routing_v2.cpp` + `gen_data.py` / `gen_tiling.py` | Python 生成 golden 与 tiling 二进制，C++ 侧跑 kernel 比对 |

两个 tiling UT 都验证了 §3 的选路逻辑：k 超过 8 时 gating 自动从 Perf 退到 EK 全加载；routing 在 dropless 且数据量小时走 20000，drop&pad 时即使数据量小也只能走 10011。

## 7. 面试与工作中怎么讲这两个算子

**Q1：softmax 和 topk 的顺序能交换吗？`renorm` 到底改变了什么？**

不能简单交换。先 softmax 再 topk（renorm = 0）得到的是全专家分布上的前 k 个概率，一行权重和小于 1；先 topk 再 softmax（renorm = 1）是在选中的 k 个专家上重新归一化，一行权重和等于 1。两者选出的专家集合相同（softmax 单调），但权重不同，对应模型里两种不同的门控实现。v2 算子用 `renorm` 属性区分，tiling key 的百位就是它。

**Q2：TopK 在向量核上怎么实现？一定要全排序吗？**

不一定。k = 1 且列数不超过 64 时，一条 `WholeReduceMax(ORDER_VALUE_INDEX)` 就能拿到最大值和下标。一般情况用硬件 `Sort32` 对每 32 个 (key, index) 对排序，超过 32 个专家再用 `MrgSort` 四路归并，最后用 `GatherMask` 的位掩码一次性抽出前 k 个值和下标。Perf 模板要求专家数是 8 的倍数、k ≤ 8，就是为了让一行能落在一个排序单元里、掩码能用一个 uint32 表示。

**Q3：routing 算子里排序做了两次，第二次为什么有必要？**

第一次排序得到"按专家分组后，每组第 i 个位置来自哪个原 slot"（sortedRowIdx）。但下游写 expanded_x 时需要的是反函数——"原 slot j 应该写到 expanded_x 的第几行"（expandedRowIdx）。第二次以 sortedRowIdx 为 key、以位置 0..N−1 为值再排一次，输出正好是这个反映射，一次排序代替了 N 次散写。两次排序前都对 key 乘 −1，因为 `Sort` 指令是降序的。

**Q4：为什么 routing 要有"全加载"模板？每个核重复排序不是浪费吗？**

通用模板的四个步骤之间需要三次全核 `SyncAll`，因为排序结果是全局的、每一步又要占满 UB。当 totalLength 不超过单核排序上限（A2 上 6144 个元素）且 x 的一行能放进 UB 时，让每个核把整个 expert_idx 排一遍，就不再需要把中间结果写回 GM 再同步。2048 个元素排两次只要 128 次 repeat，比三次同步便宜得多。代价是核数越多重复计算越多，所以 tiling 用 `IsFullLoad()` 严格限定触发条件。

**Q5：每专家的 token 数是怎么算的？为什么不用直方图指令？**

排序后相同专家号是连续的，所以一次线性扫描就能同时得到 count 和 cumsum：维护一个累计计数器，专家号跳变时写出累计值就是 cumsum；若要 count 则在跳变时重置。它只在最后一个排序核上执行一次，2048 次标量访问相对排序可以忽略。950 上另有 `MoeV2ExpertTokenOutRegBase` 等变体（本文未读，待确认其是否用了专用指令）。

**Q6：`expanded_x` 的 shape 为什么是 [tokens × k, hidden] 而不是 [tokens, k, hidden]？**

因为下游 GroupedMatMul 需要按专家把 token 分成连续的段做矩阵乘，二维布局 `[2048, 1024]` 配合 cumsum `[8]` 就能切出每段的行范围；三维 `[1024, 2, 1024]` 里同一个专家的 token 是分散的。tiling 的 `CheckOutShape` 对 dropless 场景强制 expanded_x 为二维、第一维等于 `n × k`（或 `active_num`），drop&pad 场景则是三维 `[expertNum, expertCapacity, cols]`（`moe_init_routing_v2_tiling.cpp:143-165`）。

## 8. 参考资料

- 仓库与文档：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md) · [算子开发指南](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/develop/aicore_develop_guide.md)
- 门控算子：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_gating_top_k_softmax_v2/README.md) · [aclnn 接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_gating_top_k_softmax_v2/docs/aclnnMoeGatingTopKSoftmaxV2.md) · [kernel 入口](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_gating_top_k_softmax_v2/op_kernel/moe_gating_top_k_softmax_v2.cpp) · [Perf kernel](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_gating_top_k_softmax_v2/op_kernel/moe_gating_top_k_softmax_v2_perf.h) · [Perf tiling](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_gating_top_k_softmax_v2/op_host/moe_gating_top_k_softmax_v2_tiling_perf.cpp)
- 路由算子：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_init_routing_v2/README.md) · [设计介绍](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_init_routing_v2/docs/MoeInitRoutingV2算子设计介绍.md) · [aclnn 接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_init_routing_v2/docs/aclnnMoeInitRoutingV2.md) · [tiling](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_init_routing_v2/op_host/moe_init_routing_v2_tiling.cpp) · [全加载 kernel](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_init_routing_v2/op_kernel/moe_v2_init_routing_fullload.h)
- 相关联的算子（本文未精读）：[moe_fused_topk](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_fused_topk/README.md)（sigmoid 门控与分组路由）、[moe_init_routing_quant_v2](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_init_routing_quant_v2/README.md)、[moe_finalize_routing_v2](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_finalize_routing_v2/README.md)
- Ascend C 文档：[《Ascend C 算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)（重点看 Sort / MergeSort / GatherMask 等向量指令章节）

<!-- 事实核对记录 -->
<!-- 以下断言均已用 grep 在仓库 /home/z00802863/ops-transformer（9.0.0, a138580d）中回查：
1. 属性名 renorm / output_softmax_result_flag 及默认值：moe/moe_gating_top_k_softmax_v2/op_host/moe_gating_top_k_softmax_v2_def.cpp:51-52（Attr("renorm").Int(0)，Attr("output_softmax_result_flag").Bool(false)）
2. tiling key 常量与公式：moe_gating_top_k_softmax_v2_tiling.h:170-178（BASE_ALL=100000, SCENE=1000, RENORM=100, DTYPE=10）；Perf 的 GetTilingKey 见 moe_gating_top_k_softmax_v2_tiling_perf.cpp:145-152；入口 TILING_KEY_IS(103011) 见 op_kernel/moe_gating_top_k_softmax_v2.cpp:122
3. Perf IsCapable 条件 col <= 1024 && col % 8 == 0 && k <= 8：moe_gating_top_k_softmax_v2_tiling_perf.cpp:40,96-97；注册优先级 1000 / 999 / 10000 / 20000 / 20001：*_perf.cpp:227, *_regbase_tiling_perf.cpp:229, *_ek_fullload.cpp:281, *_k_fullload.cpp:210, *_k_renorm.cpp:204；注册表为 std::map 升序遍历：common/include/tiling_base/tiling_templates_registry.h:53,97-125
4. gating kernel 关键函数名 SoftmaxFP32Perf / TopKFP32Perf / ExtractKFP32Perf / GatherMask / Sort32 / MrgSort：moe_gating_top_k_softmax_v2_perf.h:364,639,587,598-599,454,498；GenValuesMask / GenIndicesMask：moe_gating_top_k_softmax_v2_tiling_perf.cpp:42-58
5. routing 输出张量名 expanded_x / expanded_row_idx / expert_tokens_count_or_cumsum / expert_tokens_before_capacity 与属性 active_num / expert_capacity / expert_num / drop_pad_mode：moe_init_routing_v2_def.cpp:34-59；shape 约束（dropless 二维 n*k，drop&pad 三维 [expertNum, expertCapacity, cols]）：moe_init_routing_v2_tiling.cpp:143-165
6. routing key 常量 10001/10002/10011/10012/11001…/20000：moe_init_routing_v2_tiling.cpp:19-27；GetTilingKey：388-413；入口 TILING_KEY_IS(20000) → MoeV2FullLoad：op_kernel/moe_init_routing_v2.cpp:188-195
7. IsFullLoad 条件（totalLength <= sortLoopMaxElement, cols <= MAX_COLS_ONE_LOOP=16376, dropPadMode == 0, remainUbAfterSort > 0）：moe_init_routing_v2_tiling.cpp:40,694-715；sortLoopMaxElement 公式：358-361
8. 全加载 kernel 的两次 Sort 与取负 Muls(-1)：moe_v2_init_routing_fullload.h:103,125,150,165；ONE_REPEAT_SORT_NUM = 32：moe_v2_common.h:30；标量统计 expertTokensCount 循环：moe_v2_init_routing_fullload.h:204-231；scatter 写出 CopyOutX：245-284
9. v2 算子不含 sigmoid / n_group / group_topk：grep -rl 在 moe/moe_gating_top_k_softmax_v2/ 下无命中；sigmoid 出现在 moe_fused_topk/README.md:19-21；n_group/group_topk 字样出现在 moe_fused_topk/docs/*.md
10. UT 平台参数 coreNum=40, ubSize=196608：tests/ut/op_host/test_moe_gating_top_k_softmax_v2_tiling.cpp:33-36；workspace 16777216：同文件:48
未能在源码中直接确认、文中已标注"待确认"的点：Sort 指令"降序"是由两次取负和 -inf 尾部填充反推的，未查到指令文档原文；Mixtral/DeepSeek/Qwen 具体采用哪种 renorm 以及 moe_fused_topk 的分组路由语义，仓库文档未说明；950 上 MoeV2ExpertTokenOutRegBase 的实现细节未读。
-->
