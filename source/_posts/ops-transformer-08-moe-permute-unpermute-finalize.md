---
title: ops-transformer 算子精读（08）：MoE 重排与合并——permute、unpermute、finalize 的 NPU 实现
date: 2026-12-14 14:00:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, MoE, permute, Gather, Scatter]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）阅读源码整理。所有代码片段均直接摘自仓库（过长处删节并注明），文中的文件路径相对于仓库根目录。本文把 `moe_token_permute`、`moe_token_unpermute`、`moe_finalize_routing_v2` 三个算子合在一起讲：它们是 MoE 层里"专家计算"前后的两道数据搬运工序，共享同一套索引语义，拆开读反而看不全。

## 0. 为什么讲这三个算子（岗位视角）

一个 MoE 层（Mixture of Experts，混合专家）的前向可以拆成四步：**路由**（gating 为每个 token 选出 topK 个专家和权重）→ **重排**（把 token 按专家分组，让每个专家拿到一段连续的矩阵）→ **专家计算**（GroupedMatMul，见第 05 篇）→ **合并**（把每个 token 的 topK 份结果按权重加回去）。`moe_token_permute` 负责第二步，`moe_token_unpermute` / `moe_finalize_routing_v2` 负责第四步。

这两个算子几乎没有乘法，却是 MoE 性能与正确性的关键：permute 的输出布局决定了 GroupedMatMul 看到的矩阵长什么样、每段有多长；unpermute 则必须用同一份索引把结果**一一对应**地合并回去。它们也是 Ascend C 里少见的一类算子——核心不是算，而是**排序、散射（Scatter）、聚集（Gather）**，正好对应 Vector 单元上"按索引搬运数据"的一整套技巧。

| 岗位 JD 关键词 | 本算子对应的技术点 | 本文对应章节 |
|---|---|---|
| MoE / 专家并行 / dispatch-combine | permute → GroupedMatMul → unpermute/finalize 的数据流与索引契约 | §1.2、§2.2 |
| 昇腾算子开发 / Ascend C | `Sort` / `MrgSort` 原语做 argsort，`DataCopyPad` 做按行散射与聚集，`SyncAll` 核间同步 | §4.3 |
| Tiling 设计 | 多核归并排序的核数取 4 的幂、按 UB 容量算每批 token 数、H 切分与 buffer 数的联合决策 | §3.3 |
| 性能优化 | 双缓冲、乒乓缓冲、标量 `GetValue` 与搬运/向量指令的事件同步 | §5 |
| 精度 | fp16/bf16 升 fp32 累加、`CAST_RINT` 回写 | §4.3、§4.4 |

**它们在第 05 篇 GroupedMatMul 前后的位置**：GroupedMatMul 的输入是"按专家分组、组内连续"的 `[T×topK, H]` 矩阵和每组的行数，它本身不负责把 token 按专家排队——这项工作由 `moe_token_permute` 在它之前完成（输出 `permute_tokens` 与 `sorted_indices`）；GroupedMatMul 算完之后，输出仍是按专家分组的 `[T×topK, H]`，`moe_token_unpermute`（或功能更全的 `moe_finalize_routing_v2`）用 `sorted_indices` 把属于同一个 token 的 topK 行取回、乘以路由权重 `probs` 并对 topK 维求和，恢复成 `[T, H]`。换句话说，这一对算子是 GroupedMatMul 的"进料口"和"出料口"，三者通过 `sorted_indices` 这一份索引严格配套。

## 1. 算子是什么

### 1.1 基本信息

| | `moe_token_permute` | `moe_token_unpermute` | `moe_finalize_routing_v2` |
|---|---|---|---|
| 类别 | MoE 路由（token 重排） | MoE 路由（token 合并） | MoE 路由（合并 FFN 输出） |
| 输入 | `tokens` [T, H]、`indices` [T, topK] | `permutedTokens` [T×topK, H]、`sortedIndices` [T×topK]、`probsOptional` [T, topK] | `expandedX` [T×topK, H]、`expandedRowIdx`、`x1/x2/bias/scales/expertIdx` 均可选 |
| 输出 | `permute_tokens` [numOutTokens, H]、`sorted_indices` [T×topK] | `out` [T, H] | `out` [T, H] |
| dtype | tokens：BF16/FP16/FP32/INT8；indices：INT32/INT64；sorted_indices 固定 INT32 | FP16/BF16/FP32；sortedIndices 固定 INT32；probs 可与 tokens 不同类型（mix 模式） | FP16/BF16/FP32；expandedRowIdx / expertIdx 为 INT32 |
| 属性 | `num_out_tokens`（默认 0）、`padded_mode`（仅支持 false） | `padded_mode`（仅 false）、`restoreShapeOptional`（仅 nullptr） | `drop_pad_mode`（expandedRowIdx 的排列方式） |
| 芯片 | Ascend 950PR/950DT、A2、A3（950 上转调 `aclnnMoeInitRoutingV2`） | A2、A3、Kirin 9030 等（950 上转调 `aclnnMoeFinalizeRoutingV2`） | A2、A3、950、Kirin x90/9030 |
| 核心操作 | argsort ×2 + 按行散射 | 按索引取回 + 乘 probs + 对 topK 求和 | 取回 + 加 bias + 乘 scales + 求和 + 加残差 |

### 1.2 数学定义

记 token 数为 $T$、隐藏维为 $H$、每个 token 选 $K$ 个专家（topK）、专家数为 $E$。把 `indices` 展平成长度 $T \cdot K$ 的一维数组，第 $j = i \cdot K + k$ 个元素表示"第 $i$ 个 token 的第 $k$ 个专家"。

**permute**（`moe/moe_token_permute/README.md`，paddedMode 为 false 时）：

$$ \mathrm{sortedIndicesFirst} = \mathrm{argsort}(\mathrm{indices}) $$

$$ \mathrm{sortedIndicesOut} = \mathrm{argsort}(\mathrm{sortedIndicesFirst}) $$

$$ \mathrm{permuteTokens}[\mathrm{sortedIndicesOut}[j]] = \mathrm{tokens}[\lfloor j / K \rfloor] $$

直观地说：`sortedIndicesFirst[i]` 是"按专家 id 排好后，第 i 个位置原来是谁"（argsort），`sortedIndicesOut` 是它的逆置换——"第 j 个槽位排好之后去了第几行"。kernel 真正做散射时用的就是后者（见 §4.3.3 的 `CopyOut`），所以它才是 unpermute 需要的索引。

**unpermute**（`moe/moe_token_unpermute/README.md`，probs 非空时）：

$$ \mathrm{out}[i] = \sum_{k=0}^{K-1} \mathrm{probs}[i][k] \cdot \mathrm{permutedTokens}[\mathrm{sortedIndices}[i \cdot K + k]] $$

probs 为空时退化为 $K = 1$、$\mathrm{out}[i] = \mathrm{permutedTokens}[\mathrm{sortedIndices}[i]]$ 的纯取回。

**finalize**（`moe/moe_finalize_routing_v2/README.md`，记 $N$ 为 out 的行数、$e_{i,k} = \mathrm{expertIdx}[i][k]$）：

$$ \mathrm{out}[i][d] = x_1[i][d] + x_2[i][d] + \sum_{k=0}^{K-1} \mathrm{scales}[i][k] \cdot \left( \mathrm{expandedX}[\mathrm{expandedRowIdx}[i + k \cdot N]][d] + \mathrm{bias}[e_{i,k}][d] \right) $$

把 finalize 的 `scales` 换成 `probs`、令 $x_1 = x_2 = 0$、`bias` 为空，就得到 unpermute 的公式——两者做的是同一件事，finalize 多了 **可选的专家 bias**、**可选的残差支路 $x_1$/$x_2$** 和 **drop-pad 模式**。但要注意一个容易踩坑的差别：unpermute 的索引按 `[N][K]` 排（第 $(i,k)$ 个槽位在 $i \cdot K + k$），finalize 的索引按 `[K][N]` 排（在 $i + k \cdot N$，即 README 公式里的 `expandedRowIdx_{i+k*num_rows}`），同一组数值、两种排布，调用方不能混用。

<div style="border-left:4px solid #f57c00;background:#fff8e1;padding:8px 12px;margin:10px 0;">
<b>注意</b>：permute 的 README 把第三条公式写作 <code>permuteTokens[sortedIndicesFirst[i]] = tokens[i//topK]</code>，但 kernel 入口是先对 indices 排一遍得到 sortedIndicesFirst，再对它排第二遍、用第二遍的结果作为散射目的行号（§4.3.3 的 <code>DataCopyPad(dstGm[indicesLocal.GetValue(offset) * cols], ...)</code>）。按代码与 unpermute README 的 <code>T[k] = T[S[k]]</code> 对照，以 <b>sortedIndicesOut</b> 为目的行号才是自洽的；README 该处写法疑似笔误，<b>待确认</b>。
</div>

### 1.3 贯穿全文的 shape 例子

全文用这一组数字（取自指南推荐的 MoE 路由 shape，加上 GroupedMatMul 用例的 hidden）：tokens=1024、hidden=4096、num_experts=8、topk=2，tokens 为 fp16、indices 为 int32。平台以 Atlas A2（910B）为参照：向量核数 `GetCoreNumAiv()` 取 48、UB 取 192 KB = 196608 B——这两个值随 SoC/型号不同，以运行时平台信息为准，本文所有算式都写出，换成别的平台只需替换这两个数。

<div style="display:flex;gap:6px;align-items:center;margin:8px 0;flex-wrap:wrap;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">tokens [1024, 4096] fp16 = 8 MB</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">indices [1024, 2] int32 = 8 KB</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">permute_tokens [2048, 4096] fp16 = 16 MB</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">sorted_indices [2048] int32 = 8 KB</span>
  <span style="background:#f3e5f5;padding:4px 8px;border-radius:4px;">probs [1024, 2] fp16 = 4 KB</span>
  <span style="background:#e0f2f1;padding:4px 8px;border-radius:4px;">out [1024, 4096] fp16 = 8 MB</span>
</div>

| 量 | 算式 | 结果 |
|---|---|---|
| 广播后的行数 | $1024 \times 2$ | 2048 行，即 permute_tokens 的行数 |
| permute_tokens 体积 | $2048 \times 4096 \times 2$ B | 16,777,216 B = **16 MB**（fp16 下每个元素 2 B） |
| 每个专家平均分到的 token 数 | $2048 / 8$ | **256** 行（实际分布由路由决定，不一定均匀） |
| sorted_indices 体积 | $2048 \times 4$ B | **8 KB** |
| unpermute 时每个输出 token 要累加的行数 | topK | **2 行**，每行 4096 个元素 |
| unpermute / finalize 输出 | $1024 \times 4096 \times 2$ B | 8 MB |

为了让"广播 + 排序"看得见，下面用一个 4 个 token、topK=2、3 个专家的迷你例子（颜色 = 专家 id：蓝 = 专家 0，绿 = 专家 1，橙 = 专家 2）。把 `indices` 按槽位 $j = i \cdot K + k$ 展平后得到 `indices = [1, 0, 2, 0, 1, 2, 0, 1]`，按专家 id 排序、同专家内按槽位先后排列，就得到每个槽位的目的行号：

<table style="border-collapse:collapse;margin:8px 0;font-size:14px;">
  <tr style="background:#f5f5f5;">
    <th style="border:1px solid #ddd;padding:4px 10px;">槽位 j</th><th style="border:1px solid #ddd;padding:4px 10px;">来源 token</th><th style="border:1px solid #ddd;padding:4px 10px;">k</th><th style="border:1px solid #ddd;padding:4px 10px;">专家 id</th><th style="border:1px solid #ddd;padding:4px 10px;">prob</th><th style="border:1px solid #ddd;padding:4px 10px;">sortedIndicesOut[j] = 目的行</th>
  </tr>
  <tr><td style="border:1px solid #ddd;padding:4px 10px;">0</td><td style="border:1px solid #ddd;padding:4px 10px;">t0</td><td style="border:1px solid #ddd;padding:4px 10px;">0</td><td style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;">1</td><td style="border:1px solid #ddd;padding:4px 10px;">0.6</td><td style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;">3</td></tr>
  <tr><td style="border:1px solid #ddd;padding:4px 10px;">1</td><td style="border:1px solid #ddd;padding:4px 10px;">t0</td><td style="border:1px solid #ddd;padding:4px 10px;">1</td><td style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;">0</td><td style="border:1px solid #ddd;padding:4px 10px;">0.4</td><td style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;">0</td></tr>
  <tr><td style="border:1px solid #ddd;padding:4px 10px;">2</td><td style="border:1px solid #ddd;padding:4px 10px;">t1</td><td style="border:1px solid #ddd;padding:4px 10px;">0</td><td style="background:#fff3e0;border:1px solid #ddd;padding:4px 10px;">2</td><td style="border:1px solid #ddd;padding:4px 10px;">0.7</td><td style="background:#fff3e0;border:1px solid #ddd;padding:4px 10px;">6</td></tr>
  <tr><td style="border:1px solid #ddd;padding:4px 10px;">3</td><td style="border:1px solid #ddd;padding:4px 10px;">t1</td><td style="border:1px solid #ddd;padding:4px 10px;">1</td><td style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;">0</td><td style="border:1px solid #ddd;padding:4px 10px;">0.3</td><td style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;">1</td></tr>
  <tr><td style="border:1px solid #ddd;padding:4px 10px;">4</td><td style="border:1px solid #ddd;padding:4px 10px;">t2</td><td style="border:1px solid #ddd;padding:4px 10px;">0</td><td style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;">1</td><td style="border:1px solid #ddd;padding:4px 10px;">0.5</td><td style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;">4</td></tr>
  <tr><td style="border:1px solid #ddd;padding:4px 10px;">5</td><td style="border:1px solid #ddd;padding:4px 10px;">t2</td><td style="border:1px solid #ddd;padding:4px 10px;">1</td><td style="background:#fff3e0;border:1px solid #ddd;padding:4px 10px;">2</td><td style="border:1px solid #ddd;padding:4px 10px;">0.5</td><td style="background:#fff3e0;border:1px solid #ddd;padding:4px 10px;">7</td></tr>
  <tr><td style="border:1px solid #ddd;padding:4px 10px;">6</td><td style="border:1px solid #ddd;padding:4px 10px;">t3</td><td style="border:1px solid #ddd;padding:4px 10px;">0</td><td style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;">0</td><td style="border:1px solid #ddd;padding:4px 10px;">0.8</td><td style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;">2</td></tr>
  <tr><td style="border:1px solid #ddd;padding:4px 10px;">7</td><td style="border:1px solid #ddd;padding:4px 10px;">t3</td><td style="border:1px solid #ddd;padding:4px 10px;">1</td><td style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;">1</td><td style="border:1px solid #ddd;padding:4px 10px;">0.2</td><td style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;">5</td></tr>
</table>

于是 `sortedIndicesFirst = argsort(indices) = [1, 3, 6, 0, 4, 7, 2, 5]`，`sortedIndicesOut = argsort(sortedIndicesFirst) = [3, 0, 6, 1, 4, 7, 2, 5]`。散射之后 `permute_tokens` 长这样——同一个 token 出现两次（**广播**），专家 id 单调不减（**排序**），每个专家的起始行就是专家计数的**前缀和**：

<table style="border-collapse:collapse;margin:8px 0;font-size:14px;">
  <tr style="background:#f5f5f5;">
    <th style="border:1px solid #ddd;padding:4px 10px;">目的行</th><th style="border:1px solid #ddd;padding:4px 10px;">0</th><th style="border:1px solid #ddd;padding:4px 10px;">1</th><th style="border:1px solid #ddd;padding:4px 10px;">2</th><th style="border:1px solid #ddd;padding:4px 10px;">3</th><th style="border:1px solid #ddd;padding:4px 10px;">4</th><th style="border:1px solid #ddd;padding:4px 10px;">5</th><th style="border:1px solid #ddd;padding:4px 10px;">6</th><th style="border:1px solid #ddd;padding:4px 10px;">7</th>
  </tr>
  <tr>
    <td style="border:1px solid #ddd;padding:4px 10px;background:#f5f5f5;">复制自</td>
    <td style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;">t0</td><td style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;">t1</td><td style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;">t3</td>
    <td style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;">t0</td><td style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;">t2</td><td style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;">t3</td>
    <td style="background:#fff3e0;border:1px solid #ddd;padding:4px 10px;">t1</td><td style="background:#fff3e0;border:1px solid #ddd;padding:4px 10px;">t2</td>
  </tr>
  <tr>
    <td style="border:1px solid #ddd;padding:4px 10px;background:#f5f5f5;">专家区间</td>
    <td colspan="3" style="background:#e3f2fd;border:1px solid #ddd;padding:4px 10px;text-align:center;">专家 0：[0, 3)，计数 3</td>
    <td colspan="3" style="background:#e8f5e9;border:1px solid #ddd;padding:4px 10px;text-align:center;">专家 1：[3, 6)，计数 3</td>
    <td colspan="2" style="background:#fff3e0;border:1px solid #ddd;padding:4px 10px;text-align:center;">专家 2：[6, 8)，计数 2</td>
  </tr>
</table>

unpermute 时按 token 走：t0 读槽位 0、1 → 目的行 3、0，`out[0] = 0.6 × 行3 + 0.4 × 行0`；t1 读槽位 2、3 → 行 6、1；以此类推。若中间没有专家 FFN，行 3 和行 0 都是 t0，而 $0.6 + 0.4 = 1$，所以 `out[0] = t0`——这也是调试时最常用的恒等式。

**直方图 + 前缀和，还是排序？** 教科书里的 permute 常写成"直方图（数每个专家多少 token）→ 前缀和（算每个专家的起始行）→ 散射"。ops-transformer 这三个算子走的是另一条路：**对 `indices` 做 argsort**，排序本身就把"按专家分组"和"组内顺序"两件事一起定了，前缀和只是结果的副产品（上面的"专家区间"行）。排序用到了 Vector 单元的 `Sort` / `MrgSort` 原语（§4.3.1、§4.3.2），代价是 $O(n \log n)$ 而不是 $O(n + E)$；仓库里 `moe/moe_init_routing_v2` 也用同样的 `Sort<float, true>` 路线，带 PREFIX_SUM 字样 tiling key 的只有 `moe/3rd/moe_masked_scatter`（本文未展开，**待确认**其实现方式）。

## 2. 工程结构

### 2.1 目录结构（只列关键文件）

```text
moe/moe_token_permute/
├── op_host/moe_token_permute_def.cpp          # 算子定义：tokens / indices → permute_tokens / sorted_indices
├── op_host/moe_token_permute_infershape.cpp   # sorted_indices = [topK*N]，permute_tokens 行数受 num_out_tokens 影响
├── op_host/moe_token_permute_tiling.h/.cpp    # TilingData（VBS / VMS / SortOut / IndexCopy 四段）+ tiling key 1~8
├── op_kernel/moe_token_permute.cpp            # 入口：排序两遍 + 按索引拷贝，按 key 1~8 分发
├── op_kernel/moe_sort_one_core.h              # 单核排序：Cast → 取负 → Sort 原语 → Extract，只写出索引
├── op_kernel/moe_sort_multi_core.h            # 多核：VBS 各核局部排序 → VMS 4 路归并 → SortOut 输出
├── op_kernel/moe_mrgsort.h / moe_mrgsort_out.h  # 归并排序的"中间层"与"输出层"封装（MrgSort 原语）
├── op_kernel/moe_index_copy.h                 # 散射：按目的行号把 token 行 DataCopyPad 到输出
└── tests/ut/op_host/test_moe_token_permute_tiling.cpp   # 断言 tiling key 与整份 TilingData
moe/moe_token_unpermute/
├── op_host/moe_token_unpermute_tiling.h/.cpp  # tiling key 位编码 + UB 容量公式
└── op_kernel/moe_token_unpermute.h            # KernelMoeTokenUnpermute：取回 → Cast → Muls → Add → Cast
moe/moe_finalize_routing_v2/
├── op_host/moe_finalize_routing_v2_tiling.h   # TilingData（行数 / H 切分 / K 切分 / 核循环）+ key 20000~
├── op_host/moe_finalize_routing_v2_tiling_membase.cpp  # 路径决策树与 UB 公式（925 行）
└── op_kernel/moe_finalize_routing_v2.cpp + *_fp_db_all_bias.h 等  # 6 个 kernel 家族 × 有/无 bias × 混合精度
```

### 2.2 调用链路

三个算子都遵循第 01 篇讲过的"aclnn 两段式 → op_host 推导 + tiling → kernel 按 key 分发"链路。不同的是 permute 的 kernel 内部有**两个阶段、两种并行度**：排序阶段只在 0 号核做（小规模）或多核归并，散射阶段所有核一起做，中间用 `SyncAll` 隔开。

```mermaid
flowchart TD
    A["用户代码 aclnnMoeTokenPermute / aclnnMoeTokenUnpermute / aclnnMoeFinalizeRoutingV2"] --> B["op_host/op_api 两段式接口 GetWorkspaceSize + 执行"]
    B --> C["op_host Infershape 推导 permute_tokens 与 sorted_indices 的 shape"]
    C --> D["op_host Tiling 算核数 UB 分块 循环次数 写 TilingData 与 tilingKey"]
    D --> E["框架 SetBlockDim 启动 AIV 核 TilingData 随 kernel 参数下发"]
    E --> F1["permute kernel 阶段一 排序两遍得到目的行号"]
    F1 --> F1b["permute kernel 阶段二 SyncAll 后 48 核按行号散射"]
    E --> F2["unpermute kernel 按行号取回 乘 probs 对 topK 求和"]
    E --> F3["finalize kernel 取回 加 bias 乘 scales 求和 加残差"]
    F1b --> G["permute_tokens 2048 x 4096 与 sorted_indices 送入第 05 篇 GroupedMatMul"]
    G --> F2
    G --> F3
```

### 2.3 Host 与 Device 的契约：TilingData + TilingKey

| 算子 | TilingData 主要字段 | tiling key 编码 |
|---|---|---|
| permute | `coreNum, n, cols, colsAlign, topK` + 四个子结构 `vbsComputeParamsOp`（排序阶段核数/每核元素/循环）、`vmsMiddleComputeParamsOp`（中间归并核数）、`sortOutComputeParamsOp`（归并输出每轮最多 1024 个元素）、`indexCopyComputeParamsOp`（散射阶段核数、每批 token 数、UB 大小） | 基值 1 = 单核排序、2 = 多核排序；+4 `ENABLE_NUMOUTTOKENS`（num_out_tokens 生效）；+2 `SPILT_D_MODE`（一行放不进 UB、需切 H）→ 共 1~8 |
| unpermute | `hidden_size, top_k, num_out_tokens`、H 切分三元组 `hidden_splited_length/num/remain`、核切分 `tokens_core_length/remain`、token 批切分 `tokens_splited_length/num/remain`、`buffer_num` | 位叠加：+1 有 probs；+2 fp16、+4 fp32（bf16 为 0）；+8/+16/+24 表示 probs 与 tokens 类型不一致时的 probs 类型 |
| finalize | `totalCoreNum, usedCoreNum`、`H, normalH, unnormalH, hSliceNum`、`K, normalK, kSliceNum`、普通核/尾核各三级循环字段、`dropPadMode, scalesIsNull, skip1IsNull` | 20000 段：路径（CutK / DB / Cuth / CuthK2 / CuthK4 / DbAllBias / Network）× dtype（fp32 / fp16 / bf16）× 有无 bias，bf16 另有混合精度段 |

permute 的 key 用的是**算术叠加**而不是分段：`tilingKey_` 先按排序规模置 1 或 2，`Tiling4IndexCopyCompute()` 再视情况加 2 或 4，kernel 入口把 1~8 八个值逐一枚举。

## 3. Host 侧：Tiling 设计

### 3.1 算子定义（`moe_token_permute_def.cpp` 节选）

```cpp
// moe/moe_token_permute/op_host/moe_token_permute_def.cpp:23-52（删节）
this->Input("tokens").ParamType(REQUIRED)
    .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT8})
    .AutoContiguous();
this->Input("indices").ParamType(REQUIRED)
    .DataType({ge::DT_INT64, ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64, ge::DT_INT32})
    .AutoContiguous();
this->Output("permute_tokens").ParamType(REQUIRED) /* dtype 列表与 tokens 相同 */;
this->Output("sorted_indices").ParamType(REQUIRED)
    .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32});
this->Attr("num_out_tokens").AttrType(OPTIONAL).Int(0);
this->Attr("padded_mode").AttrType(OPTIONAL).Bool(false);
this->AICore().AddConfig("ascend910b");
this->AICore().AddConfig("ascend910_93");
```

两个值得注意的点：**dtype 列表是成对的**（tokens 与 indices 各 8 项一一对应，支持 int32 / int64 两种索引类型）；`sorted_indices` 无论输入什么类型都是 INT32——这就是 unpermute 的 `sortedIndices` 固定为 INT32 的来源。`infershape` 里 `sorted_indices` 的长度是 `topK * N`，`permute_tokens` 的行数则由 `num_out_tokens` 决定：小于等于 0 表示"不丢 token"，为正时取 `min(num_out_tokens, topK*N)`（`moe_token_permute_infershape.cpp:56-67`）。

### 3.2 Tiling 模板划分表

| 算子 | 触发条件 | tiling key | 实现类 |
|---|---|---|---|
| permute | `totalLength = N×topK ≤ sortLoopMaxElement`，num_out_tokens 不生效，H 不切 | 1 | `MoeSortOneCore` ×2 + `MoeindexCopyOp<T, false>` |
| permute | 同上但一行放不进 UB（切 D） | 3 | `MoeindexCopySpiltDOp` |
| permute | `totalLength > sortLoopMaxElement`（多核排序） | 2 / 4 | `MoeSortMultiCore` ×2 + 上述两种拷贝类 |
| permute | 以上任一 + num_out_tokens 生效 | +4（5/6/7/8） | 拷贝类模板参数 `ifNumOutTokens = true`，只写目的行号 < numOutTokens 的行 |
| unpermute | fp16 tokens + fp16 probs | 1 + 2 = 3 | `KernelMoeTokenUnpermute<half, int32_t, half, true>` |
| unpermute | bf16 tokens、无 probs | 0 | `KernelMoeTokenUnpermute<bfloat16_t, int32_t, bfloat16_t, false>` |
| unpermute | fp32 tokens + fp32 probs | 4 + 1 = 5 | `KernelMoeTokenUnpermute<float, int32_t, float, true>` |
| finalize | `LoadBiasAndCalcTiling` 成功（K ≤ 256 且每循环至少 1 行） | 20015 / 20016 / 20017（fp32/fp16/bf16），无 bias 为 20034~20036 | `MoeFinalizeRoutingV2FpDbAllBias<T, ISBIASEXIST>` |
| finalize | 上一条失败、`LoadHKAndCalcTiling` 成功 | 20004 / 20005 / 20003 | `MoeFinalizeRoutingV2FpDb<T, bool>` |
| finalize | 整行放不下，切 H；再按 K 选 | 20012~20014（Cuth）、20006~20011（K2/K4 展开）、20000~20002（K > 256 的 CutK） | `*Cuth` / `*CuthK2` / `*CuthK4` / `*CutK` |

### 3.3 用 §1.3 的 shape 算一遍 tiling

**permute**。先算排序阶段"一个核一次最多排多少个元素"（`moe_token_permute_tiling.cpp:420-421`）：

```cpp
// moe/moe_token_permute/op_host/moe_token_permute_tiling.cpp:420-421
sortLoopMaxElement = (aicoreParams_.ubSize - aivNum * ONE_BLOCK_BYTE) / (NUM_FOUR * NUM_TWO * NUM_FOUR) /
                     SORT32_ALIGN_ELEMENT * SORT32_ALIGN_ELEMENT;
```

注意末尾是"除以 32 再乘 32"——向下对齐到 32 的倍数，而不是连除两次。代入 $(196608 - 48 \times 32) / 32 = 6096$，对齐后 `sortLoopMaxElement = 6080`。`totalLength = 1024 × 2 = 2048 ≤ 6080`，所以走**单核排序**，基值 key = 1。

| 量 | 算式 | 结果 |
|---|---|---|
| 排序阶段核数 | `Tinlig4VBSOneCoreCompute`：needCoreNum = 1 | 1 个核，perCoreElements = 2048，perCoreLoops = 1 |
| 中间归并核数 | needCoreNum (1) ≤ `MRG_LIST_NUM` (4) | 0（不需要中间归并） |
| 散射阶段核数 | frontCoreNum = 1024 % 48 = 16，tailCoreNum = 32 | 48 个核：前 16 个各 22 个 token，后 32 个各 21 个 |
| 一行字节数 | $4096 \times 2$ | 8192 B |
| 每批 token 数 `onceUbTokenNums` | $196608 / (8192 \times 2 + 2 \times 2 \times 4) = 11.98$ | 11（分母 = 双缓冲两份行 + 每行 topK 个 int32 索引） |
| 索引区 `indicesUB` | $11 \times 2 \times 186 \times 4$ B，向上对齐 32 | 16384 B |
| 行缓冲 `tokenUB` | $11 \times 8192$ | 90112 B |
| key | 2048 == numOutTokens，不切 D | **1** |

**unpermute**（`moe_token_unpermute_tiling.cpp`）。核数取 `min(tokensNum, 48)` = 48；每个 hidden 元素在 UB 里占 `dtypeSize × (QUE_NUM + bufferNum − 1) + 4 × castNum` 字节（fp16、bufferNum = 2 时为 $2 \times 3 + 4 \times 2 = 14$ B）：

| 量 | 算式 | 结果 |
|---|---|---|
| 一批最多装多少 hidden | `AlignN((196608 − 5120) / 14 − 512, 512)` = AlignN(13165, 512) | 13056 ≥ 4096 → H 不切，`hidden_splited_num = 1` |
| buffer 数 | 从 4 开始试：`AlignN((196608 − 5120) / 18 − 512, 512)` = 9728 ≥ 4096 | **buffer_num = 4**（fp16 行缓冲四缓冲） |
| 每核 token 数 | 1024 / 48 = 21 余 16 | 前 16 核 22 个、其余 21 个（`tokens_core_length = 21, remain = 16`） |
| 索引 + probs 空间 | $21 \times 2 \times (4 + 2 + 4)$ = 420 B ≤ 剩余 122624 B | token 不再分批，`tokens_splited_num = 1` |
| key | fp16 (+2) + 有 probs (+1) | **3** |

**finalize**（`moe_finalize_routing_v2_tiling_membase.cpp:600-628` 的决策树）。`normalCoreHandleNum = ceil(1024 / 48) = 22`，`usedCoreNum = min(ceil(1024 / 22), 48) = 47`，尾核 12 行。先试"全载 bias + 整行 H + 整行 K"路径 `LoadBiasAndCalcTiling`（`:493-547`）：

| 量 | 算式 | 结果 |
|---|---|---|
| K 对齐后的列数 | int32：AlignParamV2(2, 4) = 8；fp16：AlignParamV2(2, 2) = 16 | 8、16 |
| 行缓冲 + 乒乓缓冲 | $(4096 + 0) \times 2 \times 2 + 4096 \times 2$（无 bias） | 24576 B |
| skip1 + skip2 + out 每行 | $(4096 + 0 + 4096) \times 2$ | 16384 B |
| 本核索引 | AlignParamV2(22, 4) = 24 → $24 \times 2 \times 4$ | 192 B |
| 每循环行数 | $(196608 - 24576 - 192) / (16384 + 32 + 32) = 10.45$ | **10 行** > 0 → `isCanLoadAllBias = true` |
| 循环次数 | 普通核 ceil(22 / 10) = 3（10 + 10 + 2），尾核 ceil(12 / 10) = 2 | 3 / 2 |
| key | fp16、无 bias、有 scales | **20035** → `MoeFinalizeRoutingV2FpDbAllBias<half, false>` |

### 3.4 workspace 大小

| 算子 | 公式（源码） | 本文 shape 的结果 |
|---|---|---|
| permute | `sizeof(float) × totalLength × 2 × 3 + coreNum × 32 × 2 + 16 MB`（`moe_token_permute_tiling.cpp:443-446`） | $4 \times 2048 \times 6 + 48 \times 64 + 16777216$ = **16,829,440 B**；前两项是排序的乒乓工作区与核间同步区，16 MB 是框架保留 |
| unpermute | `GetLibApiWorkSpaceSize()`（`moe_token_unpermute_tiling.cpp:365`） | 由平台库决定，本文不展开 |
| finalize | 固定 `WORKSPACE_RESERVED = 16 MB`（`moe_finalize_routing_v2_tiling.cpp:22`） | 16,777,216 B |

permute 的 `PostTiling` 还做了一件第 01 篇没见过的事：`context_->SetScheduleMode(1)`，源码注释写明"涉及核间同步的算子必须设置 schedule_mode 为 1，独占全核"——因为排序阶段与散射阶段之间有 `SyncAll`，不能与其他任务分时共享核。

## 4. Device 侧：Kernel 设计

### 4.1 kernel 入口与按 key 分发

permute 的入口把"排序两遍 + 按索引拷贝"写成了一个宏，三个阶段各用独立的 `TPipe`，排序阶段结束后 `Destroy()` 释放 UB 再进入下一阶段：

```cpp
// moe/moe_token_permute/op_kernel/moe_token_permute.cpp:29-42, 65-72（删节）
#define GENERAL_OP_IMPL(sortClass1, sortClass2, indexCopyClass, ...)                  \
    do {                                                                              \
        sortClass1<DTYPE_INDICES> op;                                                 \
        op.Init(indices, sortedIndices, userWS, t, &sortPipe);                        \
        op.Process();                                                                 \
        sortPipe.Destroy();                                                           \
        sortClass2<int32_t> op2;                                                      \
        op2.Init(sortedIndices, sortedIndices, userWS, t, &sortPipe2);                \
        op2.Process();                                                                \
        sortPipe2.Destroy();                                                          \
        indexCopyClass<__VA_ARGS__> indexCopyOp;                                      \
        indexCopyOp.Init(tokens, sortedIndices, permuteTokens, t, &MoeindexCopyPipe); \
        indexCopyOp.Process();                                                        \
    } while (0)
// ...
    if (TILING_KEY_IS(1)) {
        GENERAL_OP_IMPL(MoeSortOneCore, MoeSortOneCore, MoeindexCopyOp, DTYPE_TOKENS, false);
    } else if (TILING_KEY_IS(3)) {
        GENERAL_OP_IMPL(MoeSortOneCore, MoeSortOneCore, MoeindexCopySpiltDOp, DTYPE_TOKENS, false);
    } else if (TILING_KEY_IS(2)) {
        GENERAL_OP_IMPL(MoeSortMultiCore, MoeSortMultiCore, MoeindexCopyOp, DTYPE_TOKENS, false);
    } // ... 4 / 5 / 6 / 7 / 8 同理，分别是多核+切D、单核+numOutTokens 等组合
```

三步的语义对照 §1.2：第一遍 `op` 读 `indices`、写 `sortedIndices`（得到 sortedIndicesFirst）；第二遍 `op2` 以 `sortedIndices` 为输入、**原地**写回它的 argsort（得到 sortedIndicesOut）；第三遍 `indexCopyOp` 读 `tokens` 与 `sortedIndices`、写 `permuteTokens`。入口开头还有一句 `if (g_coreType == AIC) return;`——这是纯 Vector 算子，Cube 核直接退出。

unpermute 的入口按 §3.2 的 key 实例化 `KernelMoeTokenUnpermute<T1, T2, T3, PROBS>`（`moe_token_unpermute.cpp:50-86`），本文 shape 对应 `TILING_KEY_IS(3)` → `<half, int32_t, half, true>`。finalize 的入口声明 `KERNEL_TASK_TYPE_AIV_ONLY`，按 `ORIG_DTYPE_EXPANDED_X` 编译宏与 20000 段的 key 选择 kernel 家族（`moe_finalize_routing_v2.cpp:85-198`），本文 shape 对应 `TILING_KEY_IS(TILING_KEY_DTYPE_FLOAT16_DB_ALL_BIAS_V2_WITHOUT_BIAS)` → `MoeFinalizeRoutingV2FpDbAllBias<half, false>`。

### 4.2 数据流

permute 的两个阶段——"广播 + 排序"发生在索引上，token 本身直到散射阶段才被搬运：

```mermaid
flowchart LR
    subgraph S1["阶段一 排序 只在 0 号核执行"]
        I["GM indices 1024 x 2 int32"] --> C1["UB Cast 到 fp32 并乘 -1"]
        C1 --> SP["Sort 原语 每 32 个 key-index 对一组"]
        SP --> P["sortedIndicesFirst = argsort indices 写回 GM"]
        P --> SP2["第二遍 Sort 对 sortedIndicesFirst 再排一次"]
        SP2 --> Q["sortedIndicesOut 覆盖写回同一块 GM"]
    end
    subgraph S2["阶段二 散射 SyncAll 之后 48 个核"]
        T["GM tokens 1024 x 4096 fp16"] --> UB["UB 每批 11 个 token 行 双缓冲"]
        UB --> SC["DataCopyPad 到 dstGm 行号 x cols"]
        IDX["UB 每批 11 x 2 个目的行号"] --> SC
        SC --> O["GM permute_tokens 2048 x 4096 按专家分组"]
    end
    Q --> IDX
```

unpermute 与 finalize 的数据流是同一个骨架——"按索引取回一行 → 乘权重 → 累加"——差别只在 finalize 多了 bias 与残差支路，并且用乒/乓两块缓冲把两次取回叠起来：

```mermaid
flowchart LR
    subgraph U["moe_token_unpermute 每核约 21 个输出 token"]
        SI["GM sortedIndices 2048 个 int32"] --> IL["UB indicesLocal 每批 21 x 2 个"]
        PR["GM probs 1024 x 2 fp16"] --> PL["UB probs_tensor Cast 到 fp32"]
        PT["GM permuted_tokens 2048 x 4096"] --> G1["CopyTokenIn 取回第 k 行 8192 B"]
        IL --> G1
        G1 --> CA["Cast 到 fp32"]
        CA --> MU["Muls 乘以 probs i,k"]
        MU --> AD["Add 累加到 token_tensor0"]
        AD --> CO["Cast 回 fp16 写 GM out 1024 x 4096"]
    end
    subgraph F["moe_finalize_routing_v2 FpDbAllBias 路径"]
        ER["GM expandedRowIdx 布局为 K 在外"] --> EUB["UB expandedSrcToDstRow_"]
        EUB --> G2["取回 expandedX 的行 乒 Db0 乓 Db1"]
        G2 --> AB["Add 加 bias 可选"]
        AB --> MS["Muls 乘以 scales i,k"]
        MS --> SK["Add 累加并加上 x1 x2 可选"]
        SK --> OUT["写 GM out"]
    end
```

finalize 选哪条 kernel 路径完全由 host 侧的决策树决定，值得单独画出来，因为它体现了"优先整行、装不下再切"的通用思路：

```mermaid
flowchart TD
    S["CalcTilingData 把 N 行均分到 AIV 核 算出普通核与尾核行数"] --> N{"H 等于 5120 且 fp32 且有 x1 与 bias 且 K 为偶数"}
    N -- 是 --> O["OptimizedCutH key 20018"]
    N -- 否 --> L1{"LoadBiasAndCalcTiling K 不超过 256 且每循环至少 1 行"}
    L1 -- 成功 --> K1["isCanLoadAllBias 为真 key 20015 到 20017 及无 bias 变体"]
    L1 -- 失败 --> L2{"LoadHKAndCalcTiling 双缓冲整行 H 与 K"}
    L2 -- 成功 --> K2["isCanLoadH 为真 key 20003 到 20005"]
    L2 -- 失败 --> C["CutH 切 H 再按 K 选 CutK 或 CuthK2 或 CuthK4 或 Cuth"]
```

### 4.3 核心计算步骤

#### 4.3.1 permute 单核排序：把 argsort 交给 `Sort` 原语

`MoeSortOneCore<T>::CopyIn` 把整段 `indices` 搬进 UB，同时用 `ArithProgression` 生成 `0, 1, 2, ..., totalLength-1` 作为每个 key 的初始序号；`SortCompute` 则完成排序并**只写出序号**：

```cpp
// moe/moe_token_permute/op_kernel/moe_sort_one_core.h:64-105（删节）
template <typename T>
__aicore__ inline void MoeSortOneCore<T>::SortCompute()
{
    LocalTensor<T> inLocal = sortDataCopyInQueue.DeQue<T>();
    LocalTensor<float> expertForSourceRowLocalFp32 = inLocal[0].template ReinterpretCast<float>();
    Cast(expertForSourceRowLocalFp32, inLocal[0], RoundMode::CAST_ROUND, this->tileLength);   // 专家 id → fp32
    PipeBarrier<PIPE_V>();
    Muls(expertForSourceRowLocalFp32, expertForSourceRowLocalFp32, (float)-1, this->tileLength); // 取负
    PipeBarrier<PIPE_V>();

    int64_t duplicateNum = this->totalLength % ONE_REPEAT_SORT_NUM;                           // 32 对一组，尾部补 MIN_FP32
    if (duplicateNum > 0) {
        int duplicateIndex = this->totalLength - duplicateNum;
        uint64_t mask0 = UINT64_MAX;
        mask0 = mask0 << duplicateNum;
        mask0 = mask0 & (UINT64_MAX >> ONE_REPEAT_SORT_NUM);
        uint64_t mask[2] = {mask0, 0};
        Duplicate(expertForSourceRowLocalFp32[duplicateIndex], MIN_FP32, mask, 1, DST_BLK_STRIDE, DST_REP_STRIDE);
    }

    LocalTensor<float> concatLocal;
    LocalTensor<float> outLocal = sortDataCopyOutQueue.AllocTensor<float>();
    Concat(concatLocal, expertForSourceRowLocalFp32, outLocal, this->sortNum / ONE_REPEAT_SORT_NUM); // 拼成 key-index 交错布局
    LocalTensor<float> sortedLocal = sortedBuffer.Get<float>(GetSortLen<float>(this->sortNum));
    LocalTensor<uint32_t> sourceRowLocal = indexLocal.ReinterpretCast<uint32_t>();
    Sort<float, true>(sortedLocal, concatLocal, sourceRowLocal, outLocal, this->sortNum / ONE_REPEAT_SORT_NUM); // 每 32 个一组排序
    LocalTensor<float> sortedExpertForSourceRowLocal = outLocal[0];
    LocalTensor<uint32_t> expandDstToSrcRowLocal = outLocal[this->sortNum].template ReinterpretCast<uint32_t>();
    Extract(sortedExpertForSourceRowLocal, expandDstToSrcRowLocal, sortedLocal, this->sortNum / ONE_REPEAT_SORT_NUM); // 拆回 key 与 index
    sortDataCopyOutQueue.EnQue<float>(outLocal);
    sortDataCopyInQueue.FreeTensor(inLocal);
}
```

三个要点：

1. **key 和 index 一起排**。`Sort<float, true>` 的 `repeat` 参数是 `sortNum / 32`，即每次 repeat 处理 32 个 (专家 id, 原始序号) 对；`Concat` 把两列数据拼成原语要求的交错布局，`Extract` 再把排好的 key 与 index 拆成前后两半——`outLocal[0..sortNum)` 是排好的 key，`outLocal[sortNum..)` 是 index。`CopyOut` 只把后半段写回 GM（`moe_sort_one_core.h:117-126`），排好的专家 id 被丢弃，因为下游只需要"谁排在了第几位"。
2. **取负与 `true` 模板参数**配合决定排序方向；本机没有 CANN 的 Sort 头文件，`true` 的精确含义（升/降序开关）**待确认**，但从第二遍再排一次、再作为散射目的行号的做法看，方向本身不影响正确性——两遍一致即可。
3. **尾部补 `MIN_FP32`**：`Duplicate` 只作用于最后一组不足 32 个的位置，让补位值不影响真实元素的次序。

第二遍 `op2` 用同一份代码、以 int32 的 `sortedIndices` 为 key 再排一次，输出的 index 就是逆置换。两遍都用 `sortNum = Ceil(2048, 32) × 32 = 2048`、64 个 repeat，UB 占用见 §4.5。

#### 4.3.2 permute 多核排序：VBS → VMS → SortOut

当 `totalLength > sortLoopMaxElement` 时（UT 里的 16384 token × topk 3 用例，`test_moe_token_permute_tiling.cpp:78-101`，key = 2），排序分三段：**VBS**（每个核先对自己那段做 §4.3.1 的局部排序）、**VMS**（多核之间 4 路归并，`MrgSort` 原语，用两块 workspace 乒乓）、**SortOut**（0 号核做最后一层归并并写出索引）。host 侧 `Tinlig4VBSMultiCoreCompute` 把核数取成 $4^x$（`std::pow(4, CeilLog4(needCoreNum))`）就是为了配合"每轮 4 路归并"；该 UT 用例的期望值是 needCoreNum = 16、perCoreElements = 3072、中间归并 needCoreNum = 4。每一段结束都有 `SyncAll`：

```cpp
// moe/moe_token_permute/op_kernel/moe_sort_multi_core.h:245-265
template <typename T>
__aicore__ inline void MoeSortMultiCore<T>::VBSProcess()
{
    if (this->blockIdx < this->vbsTilingData->needCoreNum) {
        int64_t sortNum = Ceil(sortCoreLoopElements, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
        ArithProgressionSupportInt32<int32_t>(
            indexLocal, static_cast<int32_t>(this->blockIdx * blockFactor), static_cast<int32_t>(1),
            sortCoreLoopElements);                                   // 本核分段的起始序号
        for (int64_t loop = 0; loop < sortCoreLoops - 1; loop++) {
            UBSortProcess(loop, sortCoreLoopElements, sortNum);      // 局部排序并写到 workspace
            PipeBarrier<PIPE_V>();
            Adds(indexLocal, indexLocal, (int32_t)sortCoreLoopElements, sortCoreLoopElements);
        }
        sortNum = Ceil(sortCoreLastLoopElements, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
        UBSortProcess(sortCoreLoops - 1, sortCoreLastLoopElements, sortNum);
        OneCoreVMSProcess(sortCoreLoops, sortCoreLoopElements, sortCoreLastLoopElements); // 核内归并成一个有序段
    }
    AscendC::SyncAll();
}
```

#### 4.3.3 permute 散射：按目的行号搬整行

`MoeindexCopyOp` 的 `Process` 先把本批 `onceIndicesTokenNums` 个 token 的索引搬进 UB（`CopyInIndices`），等 `MTE2_S` 事件后，再分批搬入 token 行并散射。真正的散射只有一行 `DataCopyPad`：

```cpp
// moe/moe_token_permute/op_kernel/moe_index_copy.h:114-135
template <typename T, bool ifNumOutTokens>
__aicore__ inline void MoeindexCopyOp<T, ifNumOutTokens>::CopyOut(
    int64_t innerLoop, int64_t outTokenNum, DataCopyExtParams& dataCopyExtParams,
    DataCopyPadExtParams<T>& dataCopyPadExtParams)
{
    LocalTensor<T> inLocal = copyInQueue.DeQue<T>();
    int64_t offset = innerLoop * onceUbIndicesCols;
    for (int32_t tokensId = 0; tokensId < outTokenNum; tokensId++) {
        for (int32_t topKId = 0; topKId < topK; topKId++) {
            if constexpr (ifNumOutTokens == true) {
                auto indicesValue = indicesLocal.GetValue(offset);
                if (indicesValue < numOutTokens) {                       // 目的行超出 numOutTokens 的副本被丢弃
                    DataCopyPad(dstGm[indicesValue * cols], inLocal[tokensId * colsAlign], dataCopyExtParams);
                }
            } else {
                DataCopyPad(
                    dstGm[indicesLocal.GetValue(offset) * cols], inLocal[tokensId * colsAlign], dataCopyExtParams);
            }
            offset++;
        }
    }
    copyInQueue.FreeTensor(inLocal);
}
```

这就是"广播"的落点：每个输入 token 在 UB 里只有一份（`inLocal[tokensId * colsAlign]`），但外层 `topKId` 循环让它被 `DataCopyPad` 到 topK 个不同的目的行——同一个源地址、不同目的地址，不占额外 UB。`GetValue` 是标量读，所以 `Process` 里用 `SetFlag/WaitFlag<HardEvent::MTE2_S>` 保证索引已经从 GM 搬到 UB 后再读（`moe_index_copy.h:219-231`）。`num_out_tokens` 的语义也在这里：目的行号 ≥ numOutTokens 的副本直接不写，相当于在排序后截断。

#### 4.3.4 unpermute：取回 → 升精度 → 乘 probs → 累加

`CalPartOutToken` 处理"一个输出 token 的一段 hidden"，对 topK 个槽位依次取回并累加：

```cpp
// moe/moe_token_unpermute/op_kernel/moe_token_unpermute.h:231-273（删节）
template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::CalPartOutToken(
    const int64_t start_token, const int64_t h_index, const int64_t h_length, const int64_t out_token_index)
{
    if constexpr (IsSameType<T1, float>::value) {
        this->token_tensor0 = this->outque.template AllocTensor<T1>();
    }
    int64_t end_token = start_token + this->top_k;
    bool needCopyIn = false;
    float prob_value = 0;
    T2 acl_token_idx = this->indicesLocal.GetValue(start_token);          // 第 0 个槽位的目的行号
    if constexpr (PROBS) {
        prob_value = this->probs_tensor.GetValue(start_token);
        needCopyIn = acl_token_idx < this->num_out_tokens && prob_value != 0;
    } else {
        needCopyIn = acl_token_idx < this->num_out_tokens;
    }
    // 处理第一个Token数据
    if (needCopyIn) {
        CopyTokenIn(acl_token_idx, h_index, h_length);                    // GM → UB：permuted_tokens[idx * hidden + h 偏移]
        PipeBarrier<PIPE_V>();
        CalFirstToken(prob_value, h_length);                              // Cast 到 fp32（非 fp32 时），有 probs 则 Muls
    } else {
        PipeBarrier<PIPE_V>();
        Duplicate(this->token_tensor0, static_cast<float>(0), h_length);  // 被丢弃的槽位补 0
    }
    // 处理剩余的Token数据
    for (int64_t token_index = start_token + 1; token_index < end_token; token_index++) {
        acl_token_idx = this->indicesLocal.GetValue(token_index);
        // ... 同样读取 prob_value 并判断 needCopyIn ...
        if (needCopyIn) {
            CopyTokenIn(acl_token_idx, h_index, h_length);
            PipeBarrier<PIPE_V>();
            CalToken(prob_value, h_length);                               // Cast → Muls → Add 累加到 token_tensor0
        }
    }
    // 输出计算结果
    CopyOut(out_token_index, h_index, h_length);                          // Cast 回 T1（CAST_RINT）并写 GM
}
```

`CalToken` 里能看到升精度累加的全部动作（`:317-340`）：非 fp32 输入先 `Cast` 到 `token_tensor1`，`Muls(token_tensor1, token_tensor1, prob_value, h_length)` 乘权重，再 `Add(token_tensor0, token_tensor0, token_tensor1, h_length)` 累加；fp32 输入则直接在搬入的 `tokensLocal` 上 `Muls` 后 `Add`，省掉一次 `Cast`。probs 为 fp16/bf16 时也在 `CalMultiOutToken` 里先 `Cast` 成 fp32（`probs_tensor`），所以权重乘法始终在 fp32 里做。两个小优化：`prob_value == 0` 的槽位**跳过搬运**；`acl_token_idx >= num_out_tokens` 的槽位补 0——这与 permute 的 `num_out_tokens` 截断是对偶的。

#### 4.3.5 finalize：乒/乓两块缓冲掩盖取回延迟

`MoeFinalizeRoutingV2FpDbAllBias::Compute` 的主循环对每个输出行 `i`、每组两个 k（`PARALLEL_NUM = 2`）交替使用 `Db0` / `Db1` 两块缓冲：先在标量侧读出两个 k 的行号与 scale，再发出两次取回，然后在向量侧依次完成"加 bias → 乘 scale → 累加"：

```cpp
// moe/moe_finalize_routing_v2/op_kernel/moe_finalize_routing_v2_fp_db_all_bias.h:347-388, 428-448（删节）
for (int64_t i = 0; i < curRepeatTimes; i++) {
    int64_t outRowIndex = i * AlignmentProcess(tilingData_.H);
    for (int64_t j = 0; j < tilingData_.K / PARALLEL_NUM; j++) {
        /*******************************乒***********************************************/
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        int64_t expandedSrcToDstRowIndexDb0 = nLoopIdx * curCoreHandleNumPerLoop_ + i +
                                              PARALLEL_NUM * j * Int32AlignmentProcess(curCoreHandleNum_);  // dropPadMode 0/1
        int64_t expandedPermutedRowsIndexDb0 = expandedSrcToDstRow_.GetValue(expandedSrcToDstRowIndexDb0);
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        T scalesValDb0 = 1.0;
        if (tilingData_.scalesIsNull == 0) {
            scalesValDb0 = scalesLocal.GetValue(i * AlignmentProcess(tilingData_.K) + PARALLEL_NUM * j);
        }
        /*******************************乓***********************************************/
        // ... 同样读出 Db1 的行号与 scale，行号偏移多一个 Int32AlignmentProcess(curCoreHandleNum_) ...
        if (expandedPermutedRowsIndexDb0 != INVALID_ROW_INDEX) {          // -1 表示该槽位被 drop-pad 丢弃
            DataCopyPadCustom<T, DataCopyParams, DataCopyPadParams> (
                expandedPermutedTmpUbDb0, gmExpandedPermutedRows_[expandedPermutedRowsIndexDb0 * tilingData_.H],
                copyParams, padParams);
        }
        if constexpr (ISBIASEXIST) {                                      // 无 bias 时模板参数为 false，整段不编译
            DataCopyPadCustom<T, DataCopyParams, DataCopyPadParams> (biasTmpUbDb0, gmBias_[biasIndexDb0 * tilingData_.H], copyParams, padParams);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        // ...
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (expandedPermutedRowsIndexDb0 == INVALID_ROW_INDEX && /* dropPadMode 1/3 */) {
            Duplicate(expandedPermutedTmpUbDb0, (T)0, tilingData_.H);
        } else {
            if constexpr (ISBIASEXIST) {
                Add(skip1Local, expandedPermutedTmpUbDb0, biasTmpUbDb0, tilingData_.H);   // x + bias
            } else {
                Adds(skip1Local, expandedPermutedTmpUbDb0, (T)0, tilingData_.H);           // 无 bias：拷到累加缓冲
            }
        }
        // ... 首个 k：Muls(out, skip1Local, scalesValDb0)；其余 k：Muls + Add 到 out ...
    }
}
```

与 unpermute 相比有三个实现层面的差异：① 行号在 UB 里按 `[K][AlignInt32(每核行数)]` 排列（`Int32AlignmentProcess(curCoreHandleNum_)` 是第二个 k 的起始），`PrepareData` 用 `blockCount = K`、`srcStride = (totalRowNum - curCoreHandleNum) * 4` 的 `DataCopyPad` 从 GM 的 `[K][N]` 布局搬入（`:216-222`）；② `INVALID_ROW_INDEX = -1` 是 drop-pad 模式的"此槽位无效"标记，模式 1/3 下补 0 再参与乘加；③ 这条路径的乘加直接在输入类型 `T`（如 fp16）上做，没有像 unpermute 那样升到 fp32——bf16 的混合精度 key（20038~20048）才用 `float` 作为第二模板参数。

### 4.4 用 §1.3 的 shape 走一遍单个核的执行

| 阶段 | 哪个核 | 搬入 | 计算 | 搬出 |
|---|---|---|---|---|
| permute 排序 | 仅 0 号核（其余核在 `SyncAll` 等待） | indices 2048 × 4 B = 8 KB（int32）× 2 遍 | 每遍 2048 个元素：`Cast` + `Muls` + 64 个 repeat 的 `Sort` + `Extract` | 每遍写 2048 × 4 B = 8 KB 索引 |
| permute 散射 | 前 16 核各 22 个 token，后 32 核各 21 个 | 每 11 个 token 一批：$11 \times 8192$ = 90112 B；索引 22 个 token × 2 × 4 = 176 B | 无向量计算，纯搬运；每批 22 次（或 21 次）`GetValue` + `DataCopyPad` | 每个副本 8192 B，22 个 token → 44 行 → **360448 B**（21 个 token → 344064 B） |
| unpermute | 前 16 核各 22 个 token，其余 21 个 | 每批索引 42 × 4 = 168 B、probs 42 × 2 = 84 B；每 token 取回 2 行 × 8192 B → 21 个 token 共 **344064 B** | 每 token：2 次 `Cast`(4096) + 2 次 `Muls` + 1 次 `Add` + 1 次 `Cast` 回 fp16，共 6 条向量指令；21 个 token 共 126 条 | 21 × 8192 = **172032 B** |
| finalize | 46 个普通核各 22 行，尾核 12 行 | 每循环 10 行的索引与 scales；每行取回 2 × 8192 B；22 行共 **360448 B** | 每行：2 次 `Adds/Add` + 2 次 `Muls` + 2 次 `Add`（无 bias）；3 个循环（10 + 10 + 2） | 22 × 8192 = **180224 B** |

permute 整体的搬运量：散射阶段 48 个核合计读入 1024 × 8192 = 8 MB、写出 2048 × 8192 = 16 MB——输出是输入的两倍，因为每个 token 被复制了 topK = 2 份。unpermute 与 finalize 则反过来：读 16 MB（按索引、不连续地读 2048 行）、写 8 MB。

### 4.5 内存管理与 UB 容量验证

| 算子 / 阶段 | UB 缓冲 | 大小算式 | 字节数 |
|---|---|---|---|
| permute 排序（0 号核，`MoeSortOneCore::Init`） | `sortDataCopyInQueue`（int64 时为 2 倍）/ `indexBuffer` / `sortDataCopyOutQueue` / `sortedBuffer` | 2048 × 8 / 2048 × 4 / 2048 × 8 / 2048 × 8 | 16384 + 8192 + 16384 + 16384 = **57344 B（56 KB）** |
| permute 散射（`MoeindexCopyOp::Init`） | `copyInQueue`（深度 2）/ `indicesBuffer` | 2 × 90112 / 16384 | 180224 + 16384 = **196608 B（192 KB，刚好占满）** |
| unpermute（fp16 + fp16 probs，buffer_num = 4） | `tokens_inque` ×4 / `outque` / `temp_buffer0` / `temp_buffer1` / `indices_inque` / `probs_inque` / `temp_buffer2` | 4 × 8192 / 8192 / 16384 + 256 / 16384 / 168 / 84 / 168 | 32768 + 8192 + 16640 + 16384 + 168 + 84 + 168 = **74404 B（约 72.7 KB）** |
| finalize DbAllBias（无 bias，10 行/循环） | `skip1Queue` / `outQueue` / 两个乒乓缓冲 + `tmpBuf` / 索引缓冲 / `scalesQueue` | 10 × 8192 / 10 × 8192 / 3 × 8192 / 24 × 2 × 4 / 10 × 16 × 2 | 81920 + 81920 + 24576 + 192 + 320 = **188928 B（184.5 KB）** |

四组都满足 ≤ 192 KB。两个值得记住的现象：permute 的散射阶段把 UB **用满**了——`onceUbTokenNums` 的公式就是用 UB 总量除以"两份行 + 索引"得到的；finalize 即便没有 `x1`，`skip1Queue` 也按 10 行分配（`Init` 不判断 `skip1IsNull`，`:160-161`），无 bias 路径拿它当累加缓冲用（`Adds(skip1Local, ..., 0)`），所以 UB 占用比 unpermute 高得多。

<div style="border-left:4px solid #43a047;background:#f1f8e9;padding:8px 12px;margin:10px 0;">
<b>关键结论</b>：permute 的 UB 由"每批 11 个 token 行 × 双缓冲"决定，unpermute 的 UB 由"H 整行 × 四缓冲 + 两块 fp32 累加缓冲"决定，finalize 的 UB 由"每循环 10 行 × 行缓冲 + 输出缓冲"决定——三者的 tiling 公式形式不同，但都是"UB 容量 − 固定开销，再除以每单位开销"的同一套思路。
</div>

## 5. 性能设计

| 设计点 | 在这三个算子里的体现 |
|---|---|
| **排序只做必要的功** | 小规模（≤ 6080 个索引）时整个排序只在 1 个核上完成，其余核在 `SyncAll` 处等待；大规模时才启用多核 VBS + 4 路归并，核数取 $4^x$ 以减少归并轮数。排序的 key 用 fp32、index 用 int32 一起排，排完只写 4 B/元素的索引 |
| **散射/聚集不复制源数据** | permute 散射时一个 token 行在 UB 里只有一份，被 `DataCopyPad` 到 topK 个目的行；unpermute 聚集时按需取回，`prob == 0` 或越界的槽位直接跳过搬运 |
| **双缓冲 / 乒乓** | permute 散射的 `copyInQueue` 用 `TQueBind<VECIN, VECOUT, 1>` 加深度 2 的 `InitBuffer`，搬下一批时上一批还在写；unpermute 的 `buffer_num` 在 UB 允许时升到 4；finalize 用 `Db0/Db1` 两块缓冲让两次取回的 MTE2 与向量计算重叠 |
| **标量索引读取的同步** | 三处 `GetValue` 都依赖"索引已从 GM 搬到 UB"或"向量已用完缓冲"，分别用 `MTE2_S`、`V_S`、`S_MTE2`、`MTE2_V` 事件对（`SetFlag/WaitFlag`）串起来，避免整段 `PipeBarrier` |
| **升精度累加** | unpermute 把 token 与 probs 都 `Cast` 到 fp32 后 `Muls` + `Add`，最后 `CAST_RINT` 回原类型；finalize 仅 bf16 混合精度 key 走 fp32 计算 |
| **独占全核** | permute 因核间 `SyncAll` 设置 `SetScheduleMode(1)`，避免与其他任务共享核时死等 |

## 6. 调用与测试

三个算子的 aclnn 两段式接口（`op_host/op_api/aclnn_*.h`）：

```cpp
// moe/moe_token_permute/op_host/op_api/aclnn_moe_token_permute.h:24-30
aclnnStatus aclnnMoeTokenPermuteGetWorkspaceSize(
    const aclTensor* tokens, const aclTensor* indices, int64_t numOutTokens, bool paddedMode,
    const aclTensor* permuteTokensOut, const aclTensor* sortedIndicesOut, uint64_t* workspaceSize,
    aclOpExecutor** executor);
aclnnStatus aclnnMoeTokenPermute(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
```

unpermute 的签名是 `aclnnMoeTokenUnpermuteGetWorkspaceSize(permutedTokens, sortedIndices, probsOptional, paddedMode, restoreShapeOptional, out, ...)`，finalize 是 `aclnnMoeFinalizeRoutingV2GetWorkspaceSize(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional, expertIdxOptional, dropPadMode, out, ...)`。端到端示例分别在三个目录的 `examples/test_aclnn_*.cpp`。

UT 的组织方式与第 01 篇一致，但 permute 的 host 侧用例把**整份 TilingData 当字符串**比对，是学习 tiling 公式的好材料：`test_moe_token_permute_tiling.cpp` 用 2 个 token、topk 3 的小 shape 断言 key = 1，用 16384 × 3 的大 shape 断言 key = 2、needCoreNum = 16、`oneLoopMaxElements = 8096`（对应 UT faker 的 64 核 / 256 KB 平台，`tests/ut/framework_normal/common/tiling_context_faker.h:51-52`）。kernel 侧 `tests/ut/op_kernel/test_moe_token_permute.cpp` 有 9 个用例（含 int8）；finalize 的 golden 由 `tests/ut/op_kernel/finalize_routing_v2_data/gen_data.py` 生成、`compare_data.py` 比对。

## 7. 面试与工作中怎么讲这个算子

**Q1：MoE 为什么要 permute？直接按 token 做 topK 次矩阵乘不行吗？**
按 token 做意味着每次专家计算的行数不固定、权重切换频繁；permute 之后每个专家面对的是一段连续的行，GroupedMatMul 可以按组一次完成。代价是 token 被复制 topK 份（本文 shape 下 8 MB 变 16 MB），并且要额外保存一份 `sorted_indices` 供合并阶段使用。

**Q2：ops-transformer 的 permute 是怎么算"每个 token 去哪一行"的？**
对展平的 `indices` 做 argsort（`Sort` 原语，每 32 个 key-index 对一组，大规模时多核 4 路归并），得到 sortedIndicesFirst；再对它做一次 argsort 得到逆置换 sortedIndicesOut，即每个槽位的目的行号。散射阶段每个 token 行只搬进 UB 一次，按 topK 个目的行号 `DataCopyPad` 出去。它不是直方图 + 前缀和，但排序结果天然给出了每个专家的起始行。

**Q3：unpermute 和 finalize 有什么区别？**
数学上 finalize = unpermute + 可选 bias + 可选残差 $x_1$/$x_2$ + drop-pad 模式。实现上 unpermute 升 fp32 累加、按 `[N][K]` 读索引；finalize 的索引按 `[K][N]` 排，乘加直接在输入类型上做（bf16 有独立的混合精度 key），并有 6 个 kernel 家族按 UB 容量选路。

**Q4：`num_out_tokens` / drop-pad 是怎么生效的？**
permute 散射时目的行号 ≥ num_out_tokens 的副本不写（输出行数也随之减小）；unpermute 读到越界行号时补 0；finalize 用 `expandedRowIdx = -1`（`INVALID_ROW_INDEX`）标记被丢弃的槽位，drop-pad 模式 1/3 下补 0 参与乘加。

**Q5：这类算子的性能瓶颈在哪？**
不是算，而是搬：permute 写出 2 倍于输入的数据，unpermute/finalize 要按索引做不连续的行读取。所以优化手段都是围绕"让 MTE2 忙起来"——双缓冲、乒乓缓冲、跳过无效槽位、把标量 `GetValue` 与搬运用事件而不是整段屏障同步。

## 8. 参考资料

- 仓库与文档：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md)
- `moe_token_permute`：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_token_permute/README.md) · [aclnn 接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_token_permute/docs/aclnnMoeTokenPermute.md) · [tiling](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_token_permute/op_host/moe_token_permute_tiling.cpp) · [kernel 入口](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_token_permute/op_kernel/moe_token_permute.cpp) · [单核排序](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_token_permute/op_kernel/moe_sort_one_core.h) · [散射](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_token_permute/op_kernel/moe_index_copy.h)
- `moe_token_unpermute`：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_token_unpermute/README.md) · [tiling](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_token_unpermute/op_host/moe_token_unpermute_tiling.cpp) · [kernel](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_token_unpermute/op_kernel/moe_token_unpermute.h)
- `moe_finalize_routing_v2`：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_finalize_routing_v2/README.md) · [tiling 决策树](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_finalize_routing_v2/op_host/moe_finalize_routing_v2_tiling_membase.cpp) · [DbAllBias kernel](https://gitcode.com/cann/ops-transformer/blob/9.0.0/moe/moe_finalize_routing_v2/op_kernel/moe_finalize_routing_v2_fp_db_all_bias.h)
- Ascend C 文档：[《Ascend C 算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)（重点看 Sort / MrgSort 排序接口与 DataCopyPad 章节）

<!-- 事实核对记录
以下断言均已用 grep 在 /home/z00802863/ops-transformer 中回查（分支 9.0.0）：
1. permute 输出 sorted_indices 固定 INT32、属性 num_out_tokens 默认 0 / padded_mode 默认 false：moe/moe_token_permute/op_host/moe_token_permute_def.cpp:43-50（this->Output("sorted_indices") ... DataType({ge::DT_INT32, ...})；Attr("num_out_tokens").AttrType(OPTIONAL).Int(0)；Attr("padded_mode")...Bool(false)）
2. permute tiling 常量与 key 叠加规则：moe/moe_token_permute/op_host/moe_token_permute_tiling.cpp:40-44（SORT_ONE_CORE_MODE = 1, SORT_MULTI_CORE_MODE = 2, ENABLE_NUMOUTTOKENS = 4, SPILT_D_MODE = 2, SORT_LIMIT_LENGTH = 16777215）、:35（MAX_INDICES_NUM = 512）、:420-421（sortLoopMaxElement 公式，/ 32 * 32）、:459（SetScheduleMode(1)）
3. permute kernel 入口三段式宏与 key 1~8 分发、Sort 原语调用、散射 DataCopyPad：moe/moe_token_permute/op_kernel/moe_token_permute.cpp:29-42,65-81；moe_sort_one_core.h:100（Sort<float, true>(sortedLocal, concatLocal, sourceRowLocal, outLocal, this->sortNum / ONE_REPEAT_SORT_NUM)）；moe_index_copy.h:128-129（DataCopyPad(dstGm[indicesLocal.GetValue(offset) * cols], inLocal[tokensId * colsAlign], dataCopyExtParams)）
4. unpermute tiling key 位编码与 kernel 取回/乘权/累加：moe/moe_token_unpermute/op_host/moe_token_unpermute_tiling.h:32-37（TILINGKEY_PROBS = 1, TILINGKEY_FLOAT16 = 2, TILINGKEY_FLOAT = 4, MIX_* = 8/16/24）；op_kernel/moe_token_unpermute.cpp:35 与 :66-67（两个架构分支均为 TILING_KEY_IS(3) → KernelMoeTokenUnpermute<half, int32_t, half, true>）；op_kernel/moe_token_unpermute.h:240-242（indicesLocal.GetValue / probs_tensor.GetValue）、:328-331（Muls + Add(token_tensor0, token_tensor0, token_tensor1, h_length)）
5. finalize key 20035 与 DbAllBias 路径、索引布局 K 在外、INVALID_ROW_INDEX：moe/moe_finalize_routing_v2/op_kernel/moe_finalize_routing_v2.cpp:64,185-188（TILING_KEY_DTYPE_FLOAT16_DB_ALL_BIAS_V2_WITHOUT_BIAS = 20035 → MoeFinalizeRoutingV2FpDbAllBias<half, false>）；op_host/moe_finalize_routing_v2_tiling_membase.cpp:600-628（决策树 LoadBiasAndCalcTiling → LoadHKAndCalcTiling → CutH）、:493-547（每循环行数公式）；op_kernel/moe_finalize_routing_v2_fp_db_all_bias.h:216-222（blockCount = K, srcStride = (totalRowNum - curCoreHandleNum) * sizeof(int32_t)）、:362（expandedSrcToDstRow_.GetValue）；op_kernel/moe_finalize_routing_v2_common.h:28（INVALID_ROW_INDEX = -1）；op_host/moe_finalize_routing_v2_tiling.cpp:22（WORKSPACE_RESERVED = 16 MB）
6. README 公式：moe/moe_token_permute/README.md:21-29（sortedIndicesFirst=argSort(Indices); sortedIndicesOut=argSort(sortedIndicesFirst); permuteTokens[sortedIndicesFirst[i]]=tokens[i//topK]，第三条与 kernel 用法不一致，文中标"待确认"）；moe/moe_token_unpermute/README.md:24-32（T[k] = T[S[k]]; T[k] = T[k] * P[i][j]; O[i] = sum_{k=i*topK}^{(i+1)*topK-1} T[k]）；moe/moe_finalize_routing_v2/README.md:26（expandedRowIdx_{i+k*num_rows}）
7. UT 期望值：moe/moe_token_permute/tests/ut/op_host/test_moe_token_permute_tiling.cpp:97-98（key 2，needCoreNum 16，oneLoopMaxElements 8096）；tests/ut/framework_normal/common/tiling_context_faker.h:51-52（coreNum = 64, ubSize = 262144）
未能确认的问题：(a) Sort<float, true> 中模板参数 true 的精确语义（本机未找到 CANN Sort 接口头文件）；(b) Atlas A2 的 GetCoreNumAiv() = 48 与 UB = 192 KB 为本文平台假设，仓库文档中未找到明文数值；(c) permute README 第三条公式的索引名与 kernel 不一致，疑为笔误；(d) moe/3rd/moe_masked_scatter 的 PREFIX_SUM 路径未阅读。
-->
